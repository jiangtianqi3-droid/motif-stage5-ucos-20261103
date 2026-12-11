import json
from pathlib import Path
import torch
from experiments.motif_pcst_krlm_s3.src.distillation_loss import hybrid_distillation_loss


def test_one_direction_loss_has_no_teacher_gradient():
    student=torch.randn(3,50,requires_grad=True)
    teacher=torch.randn(3,50,requires_grad=True)
    loss,_=hybrid_distillation_loss(student,teacher)
    loss.backward()
    assert teacher.grad is None and torch.count_nonzero(student.grad)>0


def test_completed_real_class_ten_step_matrix():
    root=Path(__file__).resolve().parents[1]
    result=json.loads((root/'results/phase05_closure/matrix.json').read_text(encoding='utf-8'))
    assert result['completed'] and len(result['runs'])>=56
    for row in result['runs']:
        assert row['steps']==10 and row['frozen_unchanged'] and row['finite']
        assert len(row['query_ids'])==16
        assert row['gate']=='passed'
    details=json.loads((root/'results/phase05_closure/gradient_details.json').read_text(encoding='utf-8'))
    assert details['passed'] and len(details['runs'])==6
    for row in details['runs']:
        assert row['separate_Wp_bp_assertions'] and row['frozen_unchanged']
        for name in ('memory.projection.weight','memory.projection.bias'):
            assert row['history'][0]['gradients']['memory_projection']['parameter_norms'][name]==0
            assert row['history'][1]['gradients']['memory_projection']['parameter_norms'][name]>0
