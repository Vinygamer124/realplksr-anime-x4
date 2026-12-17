import torch


@torch.no_grad()
def upscale(model, x, scale=4, tile=0, pad=16):
    """x: (1,3,H,W) [0,1]. tile>0 => xử lý theo ô (đơn vị pixel LR) cho ảnh lớn."""
    _, _, h, w = x.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return model(x).clamp(0, 1)
    out = x.new_zeros(1, 3, h * scale, w * scale)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            o = model(x[:, :, ya:yb, xa:xb])
            oy, ox = (y0 - ya) * scale, (x0 - xa) * scale
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                o[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
    return out.clamp(0, 1)
