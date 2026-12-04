"""Run scripts/eval_gate.py with autograd off (inference only; avoids holding the graph of whole clips). Same arguments."""
import os, runpy, torch
torch.set_grad_enabled(False)
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_gate.py'), run_name='__main__')
