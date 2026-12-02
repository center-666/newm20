"""Export a validated 63D V11 or 83D OnePolicy deterministic actor to TorchScript."""
import argparse
import json
from pathlib import Path
import torch
from sim2sim_bridge import contract, load_actor, digest

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    c=contract(args.bundle/'env.yaml',args.bundle/'agent.yaml')
    actor,iteration=load_actor(args.bundle/'checkpoint.pt',c)
    exported=torch.jit.script(actor)
    probe=torch.linspace(-2.,2.,c['observation_dim']*16).reshape(16,c['observation_dim'])
    with torch.inference_mode():torch.testing.assert_close(exported(probe),actor(probe),rtol=0,atol=0)
    exported.save(str(args.output))
    reloaded=torch.jit.load(str(args.output))
    with torch.inference_mode():torch.testing.assert_close(reloaded(probe),actor(probe),rtol=0,atol=0)
    result=dict(input_dim=c['observation_dim'],output_dim=16,iteration=iteration,sha256=digest(args.output),
                note='Deterministic actor only; observation/action bridge still required.')
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
