#!/usr/bin/env python3
"""Run a reproducible LoRA SFT or aggregate-evidence continued pre-training stage."""
import argparse, datetime, hashlib, inspect, json, os, random, sys, traceback
from pathlib import Path

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(temp,p)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['sft','cpt'],required=True)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--model',default='/path/to/scratch/models/Qwen2.5-7B-Instruct')
    ap.add_argument('--init',type=Path);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--epochs',type=float);ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--gradient-accumulation',type=int,default=1);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--max-length',type=int);ap.add_argument('--max-steps',type=int,default=-1)
    ap.add_argument('--validate-only',action='store_true');ap.add_argument('--layers',default='')   # 2026-12-03 copy: LoRA only in layers lo-hi (layers_to_transform)
    a=ap.parse_args()
    if a.batch_size<1 or a.gradient_accumulation<1:ap.error('batch and accumulation must be positive')
    source=json.loads(a.data.read_text());data_hash=digest(a.data)
    if not source:raise ValueError('Empty training dataset')
    if a.stage=='sft':
        assert all(r['source_split']=='train' and r['messages'][-1]['role']=='assistant' and r['messages'][-1]['content'] in 'ABC' for r in source)
        rows=[{'messages':r['messages']} for r in source]
    else:
        assert all(isinstance(r['text'],str) for r in source)  # ablation copy: text rows need not come from fold D (X3 states the verified answers as text)
        rows=[{'text':r['text']} for r in source]
    assert len({r['id'] for r in source})==len(source)
    if a.init and not (a.init/'adapter_config.json').is_file():raise ValueError('Missing initialization adapter')
    epochs=a.epochs if a.epochs is not None else (2.0 if a.stage=='sft' else 3.0)
    max_length=a.max_length or (640 if a.stage=='sft' else 192)
    configuration={'stage':a.stage,'model':a.model,'data':str(a.data.resolve()),'data_sha256':data_hash,'dataset_rows':len(rows),
        'seed':a.seed,'epochs':epochs,'batch_size':a.batch_size,'gradient_accumulation':a.gradient_accumulation,'effective_batch':a.batch_size*a.gradient_accumulation,'lr':a.lr,'max_length':max_length,'max_steps':a.max_steps,
        'init_adapter':str(a.init.resolve()) if a.init else None,'layers':a.layers,'script_sha256':digest(Path(__file__))}
    if a.init:
        configuration['init_sha256']={p.name:digest(p) for p in a.init.iterdir() if p.name in ['adapter_config.json','adapter_model.safetensors','adapter_model.bin']}
    if a.validate_only:print(json.dumps(configuration,indent=2));return
    a.out.mkdir(parents=True,exist_ok=True);status_path=a.out/'status.json'
    if status_path.exists():
        old=json.loads(status_path.read_text())
        if old.get('status')=='complete' and old.get('configuration')==configuration and (a.out/'adapter/adapter_config.json').exists():
            print('Already complete:',a.out);return
        raise RuntimeError('Output directory has an existing run receipt; choose a new output directory')
    status={'status':'starting','started_utc':now(),'configuration':configuration,'pid':os.getpid(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
    save(status_path,status)
    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from peft import LoraConfig,PeftModel
        from trl import SFTConfig,SFTTrainer
        if not torch.cuda.is_available():raise RuntimeError('No CUDA device')
        random.Random(a.seed).shuffle(rows)
        tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        cfg=dict(output_dir=str(a.out),num_train_epochs=epochs,per_device_train_batch_size=a.batch_size,
                 gradient_accumulation_steps=a.gradient_accumulation,learning_rate=a.lr,lr_scheduler_type='cosine',warmup_steps=20,
                 bf16=True,logging_steps=10,save_strategy='no',report_to='none',gradient_checkpointing=True,
                 assistant_only_loss=a.stage=='sft',max_length=max_length,seed=a.seed,data_seed=a.seed,dataloader_num_workers=0)
        if a.max_steps>0:cfg['max_steps']=a.max_steps
        if a.init:cfg['gradient_checkpointing_kwargs']={'use_reentrant':False}
        supported=set(inspect.signature(SFTConfig.__init__).parameters)
        required={'assistant_only_loss','max_length','gradient_accumulation_steps'}
        if not required <= supported:raise RuntimeError('Installed SFTConfig lacks required loss/length/batch arguments')
        cfg={k:v for k,v in cfg.items() if k in supported}
        model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
        if a.init:
            model=PeftModel.from_pretrained(model,str(a.init),is_trainable=True,local_files_only=True);model.enable_input_require_grads()
            trainer=SFTTrainer(model=model,args=SFTConfig(**cfg),train_dataset=Dataset.from_list(rows),processing_class=tok)
        else:
            peft=LoraConfig(r=32,lora_alpha=64,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM',**({'layers_to_transform':list(range(int(a.layers.split('-')[0]),int(a.layers.split('-')[1])+1))} if a.layers else {}))
            trainer=SFTTrainer(model=model,args=SFTConfig(**cfg),train_dataset=Dataset.from_list(rows),processing_class=tok,peft_config=peft)
        status.update(status='training',device=torch.cuda.get_device_name(0),training_started_utc=now(),training_arguments=cfg);save(status_path,status)
        print('TRAINING',json.dumps(configuration),flush=True)
        trainer.train();trainer.save_model(str(a.out/'adapter'));save(a.out/'log_history.json',trainer.state.log_history)
        status.update(status='complete',completed_utc=now(),global_step=trainer.state.global_step,
                      adapter_sha256={p.name:digest(p) for p in (a.out/'adapter').iterdir() if p.name in ['adapter_config.json','adapter_model.safetensors','adapter_model.bin']})
        save(status_path,status);print('COMPLETE',a.out,flush=True)
    except BaseException as exc:
        status.update(status='failed',failed_utc=now(),error=repr(exc),traceback=traceback.format_exc());save(status_path,status);raise

if __name__=='__main__':main()
