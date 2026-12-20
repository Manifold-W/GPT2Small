"""Run with python -m unittest test_sequential from the nanoGPT directory."""
import json
import math
import pickle
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import train_sequential as seq


class SequentialTest(unittest.TestCase):
    def test_dcu_attention(self):
        torch.manual_seed(1337)
        config = seq.GPTConfig(block_size=16, n_layer=1, n_head=2, n_embd=32,
                               vocab_size=40, dropout=0., bias=False)
        model = seq.GPT(config)
        x = torch.randint(40, (2, 11))
        y = torch.randint(40, x.shape)
        y[-1, -2:] = -1
        logits, loss = model(x, y)
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        keys = set(model.state_dict())
        seq.enable_dcu_attention(model)
        self.assertEqual(keys, set(model.state_dict()))
        actual, new_loss = model(x, y)
        new_loss.backward()
        torch.testing.assert_close(actual, logits)
        for expected, param in zip(grads, model.parameters()):
            torch.testing.assert_close(param.grad, expected)

    def test_pass_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ('train', 'val'):
                (root / f'{name}.bin').write_bytes(struct.pack('<40H', *range(40)))
            (root / 'meta.pkl').write_bytes(pickle.dumps({'vocab_size': 40}))
            with patch.multiple(seq, dataset=str(root), block_size=4, batch_size=2,
                                gradient_accumulation_steps=2, n_layer=1, n_head=1,
                                n_embd=16, device='cpu', dtype='float32', wandb_log=False,
                                warmup_iters=0, eval_interval=2, eval_iters=1, history_interval=2,
                                out_dir=str(root / 'full')):
                data = seq.mapped_tokens(root / 'train.bin')
                x, y = seq.sequential_batch(data, 32, 7)
                self.assertEqual(x.flatten().tolist(), list(range(32, 40)))
                self.assertEqual(y.flatten().tolist(), [*range(33, 40), -1])
                seq.main()
                rows = [json.loads(line) for line in (root / 'full/metrics.jsonl').read_text().splitlines()]
                self.assertEqual([r['data/tokens_seen'] for r in rows], [0, 16, 32, 39])
                self.assertEqual([r['iter'] for r in rows if 'val/loss' in r], [0, 2, 3])
                self.assertEqual(rows[-1]['data/epoch'], 1)
                self.assertEqual(rows[-1]['val/perplexity'], math.exp(rows[-1]['val/loss']))
                # Compare with a single forward over the whole batch, including the short tail.
                history = root / 'full/ckpt_000002.pt'
                state = torch.load(history, weights_only=True)
                torch.manual_seed(seq.seed)
                model = seq.GPT(seq.GPTConfig(**state['model_args']))
                for i, offset, count in [(1, 0, 16), (3, 32, 7)]:
                    if i == 3:
                        model.load_state_dict(state['model'])
                    _, loss = model(*seq.sequential_batch(data, offset, count))
                    self.assertAlmostEqual(rows[i]['train/step_loss'], loss.item(), places=5)
                with patch.multiple(seq, init_from='resume', resume_path=str(history),
                                    out_dir=str(root / 'resume')):
                    seq.main()
                full, resumed = [torch.load(root / name / 'ckpt.pt', weights_only=True)
                                 for name in ('full', 'resume')]
                for key, value in full['model'].items():
                    self.assertTrue(torch.equal(value, resumed['model'][key]), key)
