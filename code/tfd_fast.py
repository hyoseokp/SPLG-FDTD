"""Forward-only TorchFDTD path for reference data (no adjoint boundary trace), after the NCS driver's patch:
same update order (update_E, inject E, update_H, inject H, observe, blockwise spectrum) without the recording."""
import torch


def enable():
    import torchfdtd.reversible_cpml as _rc
    if getattr(_rc, "_lh_fast", False):
        return
    orig = _rc.ReversibleCPMLSimulation._run

    def _forward_only(epsilon, project, spectral):
        system = _rc._System(project, epsilon.detach(), prepare_kernels=False,
                             observation_monitors=None if spectral is None else spectral.observers)
        from torchfdtd.cuda_kernels import FusedYeeCUDA
        system.kernel = FusedYeeCUDA(system.grid, direct_views=True)
        steps = project.region.steps
        block = steps if spectral is None else spectral.block_size
        samples = system.grid.E.new_empty((block, len(system.monitors)))
        signals = samples if spectral is None else spectral.zeros()
        for step in range(steps):
            e, h, *_ = system.state()
            system.kernel.update_E(); system.inject(e, "E", step)
            system.kernel.update_H(); system.inject(h, "H", step)
            system.current_step = step + 1
            row = step % block
            samples[row] = system.observe(system.state())
            if spectral is not None and (row + 1 == block or step + 1 == steps):
                spectral.accumulate(signals, samples[:row + 1], step - row)
        return signals

    def _run(self, epsilon, spectral, *, fixed_epsilon):
        if torch.is_grad_enabled() or not epsilon.is_cuda or spectral is None:
            return orig(self, epsilon, spectral, fixed_epsilon=fixed_epsilon)
        project, interval = self._snapshot()
        from torchfdtd.cuda_bootstrap import prepare_cuda_kernels
        prepare_cuda_kernels()
        a, b = interval
        eff = fixed_epsilon.clone()
        eff[:, :, a:b + 1] = epsilon[:, :, a:b + 1]
        with torch.no_grad():
            signals = _forward_only(eff, project, spectral)
        return spectral.result(signals, dict(forward_only=True))

    _rc.ReversibleCPMLSimulation._run = _run
    _rc._lh_fast = True
