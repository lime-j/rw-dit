"""Custom-op autograd VJPs for the two-stream fused training backend (fused_train)."""

import torch


def _norm(x, gain, inv, prefix, da, carrier=None):
    if x.numel() // 1536 in (32768, 36864):
        from .e8_native_norm_backward_streamed_v4 import native_norm_backward_streamed

        return native_norm_backward_streamed(x, gain, inv, prefix, carrier=carrier, da=da)
    from .e8_native_norm_backward_fast_v4 import native_norm_backward_fast

    return native_norm_backward_fast(x, gain, inv, prefix, carrier=carrier, da=da)


def _reader_parts(
    x,
    gain,
    wd,
    wu,
    ww,
    pre,
    inv,
    nc,
    logits,
    hidden,
    scale,
    gout,
    gcontrol,
    mult,
    eps,
    project_down=True,
):
    from .e8_native_reader_backward_streamed_v4 import native_direction_backward_streamed

    gc = (gcontrol / 2).flatten(0, -2)
    db = (gc @ ww).reshape_as(x)
    if logits is None:
        from .e8_native_direction_remat_logits_v7 import native_direction_remat_logits

        prefix, dl, ds, dshift = native_direction_remat_logits(
            x, gain, inv, hidden.flatten(0, -2), wu, scale, gout, db, mult, eps
        )
    else:
        prefix, dl, ds, dshift = native_direction_backward_streamed(
            x, gain, inv, logits, scale, gout, db, mult, eps, rows=8
        )
    del db
    dl = dl.flatten(0, -2)
    gu = dl.T @ hidden.flatten(0, -2)
    gh = (dl @ wu).reshape_as(pre)
    gp = (torch.ops.aten.silu_backward.default(gh, pre) / 2).flatten(0, -2)
    flat_nc = nc.flatten(0, -2)
    gd, gw = gp.T @ flat_nc, gc.T @ flat_nc
    da = (gp @ wd).reshape_as(x) if project_down else gp
    return prefix, da, gd, gu, gw, ds, dshift


@torch.library.custom_op('lakonlab::e8_native_modulated_reader_vjp_v4', mutates_args=())
def native_modulated_reader_vjp(
    x: torch.Tensor,
    gain: torch.Tensor,
    wd: torch.Tensor,
    wu: torch.Tensor,
    ww: torch.Tensor,
    pre: torch.Tensor,
    inv: torch.Tensor,
    nc: torch.Tensor | None,
    logits: torch.Tensor | None,
    hidden: torch.Tensor,
    scale: torch.Tensor,
    gout: torch.Tensor,
    gcontrol: torch.Tensor,
    carrier: torch.Tensor | None,
    mult: float,
    eps: float,
    cute_strategy: str = '',
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    with torch.autocast('cuda', enabled=False):
        if (
            cute_strategy == 'joint_lut_tail_v46'
            and logits is None
            and nc is not None
            and x.shape[:2] in ((128, 256), (128, 288))
            and x.shape[-1] == 1536
            and wd.shape == (24, 1536)
            and wu.shape == (1536, 24)
            and all(v.dtype == torch.float32 for v in (x, gain, inv))
            and all(
                v.dtype == torch.bfloat16
                for v in (wd, wu, ww, pre, hidden, scale, gout, gcontrol, nc)
            )
            and all(
                v.is_contiguous()
                for v in (x, gain, inv, wd, wu, ww, pre, hidden, scale, gout, gcontrol, nc)
            )
            and (carrier is None or carrier.is_contiguous())
        ):
            from .e8_native_modulated_reader_backward_lut_v44 import (
                native_modulated_reader_backward,
            )

            gc = (gcontrol / 2).flatten(0, -2)
            dx, dg, dl, gp, ds, dshift = native_modulated_reader_backward(
                x, gain, inv, hidden, pre, wu, wd, scale, gout, gc, ww, carrier, mult, eps
            )
            dl = dl.flatten(0, -2)
            gp = gp.flatten(0, -2)
            gu = dl.T @ hidden.flatten(0, -2)
            gd, gw = gp.T @ nc.flatten(0, -2), gc.T @ nc.flatten(0, -2)
            return dx, dg, gd, gu, gw, ds, dshift

        prefix, da, gd, gu, gw, ds, dshift = _reader_parts(
            x, gain, wd, wu, ww, pre, inv, nc, logits, hidden, scale, gout, gcontrol, mult, eps
        )
        dx, dg = _norm(x, gain, inv, prefix, da, carrier)
    return dx, dg, gd, gu, gw, ds, dshift


@native_modulated_reader_vjp.register_fake
def _fake(
    x,
    gain,
    wd,
    wu,
    ww,
    pre,
    inv,
    nc,
    logits,
    hidden,
    scale,
    gout,
    gcontrol,
    carrier,
    mult,
    eps,
    cute_strategy='',
):
    return (
        torch.empty_like(x),
        torch.empty_like(gain),
        wd.new_empty(wd.shape),
        wu.new_empty(wu.shape),
        ww.new_empty(ww.shape),
        torch.empty_like(scale),
        torch.empty_like(scale),
    )


@torch.library.custom_op('lakonlab::e8_native_joint_reader_writer_vjp_v4', mutates_args=())
def native_joint_reader_writer_vjp(
    h: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    writer_logits: torch.Tensor,
    delta: torch.Tensor,
    y: torch.Tensor,
    gain: torch.Tensor,
    wd: torch.Tensor,
    wu: torch.Tensor,
    ww: torch.Tensor,
    pre: torch.Tensor,
    inv: torch.Tensor,
    nc: torch.Tensor | None,
    logits: torch.Tensor | None,
    hidden: torch.Tensor,
    scale: torch.Tensor,
    gout: torch.Tensor,
    gcontrol: torch.Tensor,
    carrier: torch.Tensor | None,
    mult: float,
    eps: float,
    row_tile: int,
    writer_stats: torch.Tensor | None = None,
    cute_backward: bool = False,
    cute_strategy: str = '',
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    use_cute = (
        cute_backward
        and y.shape[0] == 128
        and y.shape[1] in (256, 288)
        and y.shape[-1] == 1536
        and wd.shape == (24, 1536)
        and all(v.dtype == torch.bfloat16 for v in (value, gate, writer_logits, delta, wd, pre))
    )
    with torch.autocast('cuda', enabled=False):
        if (
            cute_strategy == 'joint_lut_tail_v46'
            and use_cute
            and nc is not None
            and logits is None
            and writer_stats is not None
        ):
            if carrier is not None:
                from .e8_native_joint_backward_sigmoid_lut_guard_v43 import (
                    native_joint_backward_cute,
                )
            else:
                from .e8_native_joint_backward_gh_warp_guard_v40 import (
                    native_joint_backward_cute,
                )

            gc = (gcontrol / 2).flatten(0, -2)
            core = native_joint_backward_cute(
                h,
                value,
                gate,
                writer_logits,
                delta,
                gain,
                inv,
                writer_stats,
                hidden,
                pre,
                wu,
                wd,
                scale,
                gout,
                gc,
                ww,
                carrier,
                mult,
                eps,
            )
            dh, dv, dq, dl, dt, dgain, reader_dl, gp, ds, dshift = core[:10]
            reader_dl = reader_dl.flatten(0, -2)
            gp = gp.flatten(0, -2)
            gu = reader_dl.T @ hidden.flatten(0, -2)
            gd, gw = gp.T @ nc.flatten(0, -2), gc.T @ nc.flatten(0, -2)
            return dh, dv, dq, dl, dt, dgain, gd, gu, gw, ds, dshift

        prefix, da, gd, gu, gw, ds, dshift = _reader_parts(
            y,
            gain,
            wd,
            wu,
            ww,
            pre,
            inv,
            nc,
            logits,
            hidden,
            scale,
            gout,
            gcontrol,
            mult,
            eps,
            project_down=True,
        )
        if writer_stats is None:
            from .e8_native_norm_writer_partial_v4 import native_norm_writer_backward_partial

            dh, dv, dq, dl, dt, dgain = native_norm_writer_backward_partial(
                h, value, gate, writer_logits, delta, y, gain, inv, prefix, da, carrier, row_tile
            )
        else:
            from .e8_native_norm_writer_cached_v5 import native_norm_writer_backward_cached

            dh, dv, dq, dl, dt, dgain = native_norm_writer_backward_cached(
                h,
                value,
                gate,
                writer_logits,
                delta,
                y,
                gain,
                inv,
                prefix,
                da,
                writer_stats,
                carrier,
                row_tile,
            )
    return dh, dv, dq, dl, dt, dgain, gd, gu, gw, ds, dshift


@native_joint_reader_writer_vjp.register_fake
def _joint_fake(
    h,
    value,
    gate,
    writer_logits,
    delta,
    y,
    gain,
    wd,
    wu,
    ww,
    pre,
    inv,
    nc,
    logits,
    hidden,
    scale,
    gout,
    gcontrol,
    carrier,
    mult,
    eps,
    row_tile,
    writer_stats=None,
    cute_backward=False,
    cute_strategy='',
):
    return tuple(
        x.new_empty(x.shape)
        for x in (h, value, gate, writer_logits, delta, gain, wd, wu, ww, scale, scale)
    )


def native_final_reader_vjp(
    x, gain, wd, wu, inv, nc, pre, hidden, logits, g, mult, eps, cute_strategy=''
):
    """Backward pass for the final read-only GatedResidual module."""
    with torch.autocast('cuda', enabled=False):
        if (
            cute_strategy == 'joint_lut_tail_v46'
            and x.is_cuda
            and x.shape[:2] in ((128, 256), (128, 288))
            and x.shape[-1] == 1536
            and gain.shape == (2, 768)
            and inv.numel() == x.numel() // 768
            and wd.shape == (24, 1536)
            and wu.shape == (1536, 24)
            and nc.shape == x.shape
            and logits.shape == x.shape
            and pre.numel() == x.shape[0] * x.shape[1] * 24
            and hidden.shape == pre.shape
            and g.shape == (*x.shape[:-1], 768)
            and all(v.dtype == torch.float32 for v in (x, gain, inv, g))
            and all(v.dtype == torch.bfloat16 for v in (wd, wu, nc, pre, hidden, logits))
            and all(
                v.is_contiguous() for v in (x, gain, inv, wd, wu, nc, pre, hidden, logits, g)
            )
        ):
            from .e8_native_final_reader_backward_cute_v28 import native_final_reader_backward

            dx, dg, dl, gp = native_final_reader_backward(
                x, gain, inv, logits, pre, wu, wd, g, mult, eps
            )
            gu = dl.flatten(0, -2).T @ hidden.flatten(0, -2)
            gd = gp.T @ nc.flatten(0, -2)
            return dx, dg, gd, gu

        from .e8_native_reader_backward_v4 import native_read_direction_backward

        dn, dl = native_read_direction_backward(x, gain, inv, logits, g, mult, eps)
        dl = dl.flatten(0, -2)
        gu = dl.T @ hidden.flatten(0, -2)
        gh = (dl @ wu).reshape_as(pre)
        gp = (torch.ops.aten.silu_backward.default(gh, pre) / 2).flatten(0, -2)
        gd = gp.T @ nc.flatten(0, -2)
        da = (gp @ wd).reshape_as(x)
        dx, dg = _norm(x, gain, inv, dn, da)
    return dx, dg, gd, gu
