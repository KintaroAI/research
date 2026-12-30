"""F392. Check displacements, thresholds, priors and sequencing on CPU."""
import donor_probe
import hedge_probe


if __name__=='__main__':
    assert __debug__
    hedge_probe.controls()
    donor_probe.tests()
    print('Checked all substitutions and thresholds plus the F391 mixture controls')
