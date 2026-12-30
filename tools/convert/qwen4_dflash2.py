"""Build a DFlash-2 overlay weight set for Qwen4-35B-A3B from an existing converted set and a RadixArk DFlash-2 release."""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from rapidtt.nn.weights import Writer

from .glimmer import matrices
from .release import Converter, Release


class _Formats:
    def __init__(self, mat_fmt):
        self.mat_fmt = mat_fmt

    def of(self, name):
        if name.endswith(('norm', 'norms', '.base', '.before', '.after', '.hidden')):
            return 'bf16'
        return self.mat_fmt


class _OverlayWriter(Writer):
    def __init__(self, folder, index):
        self.folder, self.index = Path(folder), index

    def has(self, name, shape, format):
        return False


def build(src_set, dflash_dir, dst_set, mat_fmt='bfp8'):
    src_set, dflash_dir, dst_set = Path(src_set), Path(dflash_dir), Path(dst_set)
    if dst_set.exists():
        shutil.rmtree(dst_set)
    dst_set.mkdir(parents=True)
    src_idx = json.loads((src_set/'index.json').read_text())
    dst_idx = dict(src_idx, tensors={})
    linked = set()
    for name, info in src_idx['tensors'].items():
        if name.startswith('draft.') and name != 'draft.head':
            continue
        dst_idx['tensors'][name] = info
        fn = info['file']+'.bin'
        if fn not in linked:
            os.symlink(src_set/fn, dst_set/fn)
            linked.add(fn)
    out = _OverlayWriter(dst_set, dst_idx)
    draft = Release(dflash_dir)
    cfg = json.loads((dflash_dir/'config.json').read_text())
    c, file = Converter(draft, out, _Formats(mat_fmt), {}), 'dflash2'
    c.matrix('draft.into', 'fc', file=file)
    c.norm('draft.into_norm', 'hidden_norm', file, 'bf16')
    for i in range(cfg['num_hidden_layers']):
        name, at = f'draft.{i}', f'layers.{i}'
        c.vectors(name+'.norms', *(draft(f'{at}.{x}_layernorm.weight') for x in ('input', 'post_attention')), format='bf16', file=file)
        matrices(c, name, at, False, file)
        c.vectors(name+'.mixer.norms', *(draft(f'{at}.self_attn.{x}_norm.weight') for x in 'qk'), format='bf16', file=file)
        for mine, theirs in dict(mixer='attention', ffn='mlp').items():
            c.matrix(f'{name}.{mine}_conv.kernel', f'{at}.{theirs}_conv.kernel_projection', file=file)
            c.vectors(f'{name}.{mine}_conv.base', *np.concatenate(draft(f'{at}.{theirs}_conv.base_kernel')), format='bf16', file=file)
    c.norm('draft.norm', 'norm', file, 'bf16')
    for mine, theirs in dict(before='predecessor', after='successor').items():
        c.table('draft.'+mine, f'candidate_selector.{theirs}_codebook', file, 'bf16')
    c.matrix('draft.hidden', 'candidate_selector.hidden_projection', format='bf16', file=file)
    out.close()


if __name__ == '__main__':
    build(*sys.argv[1:])
