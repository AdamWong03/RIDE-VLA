"""Conservative preflight: protects against trainer silently dropping distillation."""
import ast
import pathlib
import sys

path = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'starVLA/training/train_starvla.py')
text = path.read_text(encoding='utf-8')
root = ast.parse(text)
class Scanner(ast.NodeVisitor):
    def __init__(self):
        self.loss_keys = set()
        self.ema_calls = []
        self.steps = []
    def visit_Subscript(self,node):
        if isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str):
            if node.slice.value in {'loss','action_loss'}:
                self.loss_keys.add(node.slice.value)
        self.generic_visit(node)
    def visit_Call(self,node):
        if isinstance(node.func,ast.Attribute):
            if node.func.attr == 'update_ema': self.ema_calls.append(node.lineno)
            if node.func.attr == 'step': self.steps.append(node.lineno)
        self.generic_visit(node)
scan=Scanner();scan.visit(root)
print('Trainer:',path)
print('Observed loss keys:', sorted(scan.loss_keys))
print('update_ema call lines:',scan.ema_calls)
if 'loss' not in scan.loss_keys or not scan.ema_calls:
    print('NOT READY: must backward output_dict["loss"] and run update_ema once per successful optimizer update.')
    sys.exit(1)
print('PRELIMINARY PASS: inspect the actual control flow and accumulation guard manually.')
