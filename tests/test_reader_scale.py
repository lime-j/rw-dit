import torch
from lakonlab.models.architectures.lightningdit.modules import GatedResidual
from tools.probe_reader_scale import measure


def test_scale_and_energy_identity():
    torch.manual_seed(51)
    for k in (2,4,6,8):
        m = GatedResidual(16, num_branches=k, bottleneck_dim=4)
        m.read_geometry = 'direction'
        torch.nn.init.normal_(m.input_mix_weight_up.weight, std=.2)
        x = torch.randn(2,7,k*16)
        a = m.mix(x)[0]
        stats = measure(m,x,a)
        torch.testing.assert_close(stats['reference_energy'], stats['reference_diagonal_energy']+stats['reference_cross_energy'])
        torch.testing.assert_close(stats['reference_rms'], stats['actual_rms'])
        m.read_multiplier = 2
        torch.testing.assert_close(m.mix(x)[0],a)
        m.read_multiplier = 4
        torch.testing.assert_close(m.mix(x)[0],a)
        assert stats['gated_clamp'].sum() == 0


def test_antipodal_reference_clamp():
    m = GatedResidual(16, num_branches=2, bottleneck_dim=4)
    m.read_geometry = 'direction'
    x = torch.randn(2,7,16)
    x = torch.cat((x,-x),-1)
    stats = measure(m,x,m.mix(x)[0])
    assert (stats['reference_clamp'] == 1).all()
    torch.testing.assert_close(stats['normalized_cosine0_1'], -torch.ones(2))
