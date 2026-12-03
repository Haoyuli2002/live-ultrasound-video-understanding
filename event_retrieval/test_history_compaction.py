import copy
import unittest
import torch
from .test_train import components


class HistoryCompactionTests(unittest.TestCase):
    def test_masked_slots_removed_without_changing_coordinates_outputs_or_gradients(self):
        torch.manual_seed(72)
        _, packed, _ = components()
        packed.eval()
        with torch.no_grad():
            packed.frame_positions.normal_()
            packed.event_positions.normal_()
        reference = copy.deepcopy(packed)
        reference.compact_history = False
        mask = torch.tensor([[[1,1,0,0],[1,0,0,0],[1,1,0,0]],
                             [[1,0,0,0],[0,0,0,0],[1,1,1,0]],
                             [[0,0,0,0],[0,0,0,0],[0,0,0,0]]], dtype=torch.bool)
        values = torch.randn(3,3,4,4,32).masked_fill(~mask[...,None,None], float('nan'))
        actual_input = values.clone().requires_grad_()
        expected_input = values.clone().requires_grad_()
        shapes = []
        hook = packed.visual_projection.register_forward_pre_hook(lambda module,args:shapes.append(args[0].shape))
        actual, actual_mask = packed.encode_long(actual_input, mask)
        hook.remove()
        expected, expected_mask = reference.encode_long(expected_input, mask)
        self.assertEqual(shapes, [torch.Size([3,5,4,32])])  # 12 -> 5 frame slots, all evidence retained.
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
        torch.testing.assert_close(actual_mask, expected_mask)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertFalse(actual_mask[2].any())
        def gradients(module, output, inputs):
            return torch.autograd.grad(output.square().sum(), [inputs,module.long.queries,
                module.visual_projection.weight,module.frame_positions,module.event_positions])
        for got,want in zip(gradients(packed,actual,actual_input), gradients(reference,expected,expected_input)):
            torch.testing.assert_close(got,want,atol=3e-5,rtol=2e-4)

    def test_empty_and_fully_masked_history_remain_finite(self):
        _,model,_=components();model.eval()
        for frames in (torch.empty(2,0,0,4,32),torch.full((2,3,4,4,32),float('nan'))):
            mask=torch.zeros(frames.shape[:3],dtype=torch.bool)
            prefix,valid=model.encode_long(frames,mask)
            self.assertTrue(torch.isfinite(prefix).all())
            self.assertEqual(prefix.abs().sum().item(),0)
            self.assertFalse(valid.any())
