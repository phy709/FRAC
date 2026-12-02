"""Export a Sa2VA checkpoint to Hugging Face format.
"""
import argparse
import ast
import json
import os
import sys
import shutil
from pathlib import Path
from frac.stage1.data import atomic_json, sha256 as file_sha


def checked_load(model, state, **kwargs):
    # Checkpoint may omit frozen base weights, but no trainable weight may vanish.
    import torch
    required = {k for k, p in model.named_parameters() if p.requires_grad}
    missing = sorted(required - set(state))
    if missing:
        raise RuntimeError(f'Checkpoint omits {len(missing)} trainable keys: {missing[:5]}')
    result = model.load_state_dict(state, **kwargs)
    if result.unexpected_keys or (set(result.missing_keys) & required):
        raise RuntimeError(f'Checkpoint reload mismatch: {result}')
    print('P4_TRAINABLE_RELOAD_KEYS_OK', len(required), flush=True)
    return result


class OfficialCLI(ast.NodeTransformer):
    def __init__(self, model, config, checkpoint, output):
        self.model, self.config, self.checkpoint, self.output = model, config, checkpoint, output
        self.changes = []

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'load_state_dict'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'model'):
            node.func = ast.Name(id='checked_load', ctx=ast.Load())
            node.args.insert(0, ast.Name(id='model', ctx=ast.Load()))
            self.changes.append('trainable-key reload assertion')
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'system'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'os'
                and node.args and isinstance(node.args[0], ast.JoinedStr)
                and isinstance(node.args[0].values[0], ast.Constant)
                and str(node.args[0].values[0].value).startswith('cp -pr ./projects/sa2va/hf/')):
            return ast.copy_location(ast.Call(func=ast.Name(id='copy_hf_files', ctx=ast.Load()), args=[], keywords=[]), node)
        return node


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--syntax-only', action='store_true')
    a = p.parse_args()
    a.config=a.config.resolve(strict=True); a.checkpoint=a.checkpoint.resolve(strict=True); a.output=a.output.resolve()
    if 'sam3' not in a.config.name.lower():
        raise ValueError('Official Sa2VA export chooses SAM3 by config basename; require sam3 in name')
    REPO=a.repo.resolve(strict=True)
    source = REPO / 'tools/convert_to_hf.py'
    transform = OfficialCLI('sa2va', str(a.config.resolve()), str(a.checkpoint.resolve()), str(a.output.resolve()))
    tree = ast.fix_missing_locations(transform.visit(ast.parse(source.read_text())))
    code = compile(tree, str(source), 'exec')
    print('OFFICIAL_EXPORT_ADAPTER', transform.changes, flush=True)
    if a.syntax_only:
        return
    if a.output.exists():
        raise FileExistsError(a.output)
    sys.argv = [str(source), str(a.config), str(a.checkpoint), '--save-path', str(a.output)]
    sys.path.insert(0,str(REPO))
    def copy_hf_files():
        shutil.copytree(REPO / 'projects/sa2va/hf/models_qwen3vl_sam3',
                        a.output, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    exec(code, {'__name__': '__main__', '__file__': str(source),
                'checked_load': checked_load, 'copy_hf_files': copy_hf_files})
    atomic_json(a.output / 'P4_export_provenance.json', {
        'official_source': str(source), 'source_sha256': file_sha(source),
        'adapter_changes': transform.changes,
        'config_sha256': file_sha(a.config), 'checkpoint_sha256': file_sha(a.checkpoint),
        'model': 'sa2va',
    })


if __name__ == '__main__':
    main()
