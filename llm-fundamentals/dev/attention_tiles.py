"""F180. Batched causal searches shared by aligned tiles of neighboring queries."""
import math
import torch
import torch.nn.functional as F

import search_tree as tree


def layout(k, v, anchors, q0, parts, recent, beam):
    """Index disjoint weighted cells and local keys for a batch of causal searches.

    One shared table per head holds original KV and aligned subgroup means.
    Only detached anchor scores decide which integer rows to gather. Values and
    means in the table stay on the gradient path.
    """
    if parts not in (1, 2, 4, 8, 16):
        raise ValueError('choose between one and sixteen dyadic groups')
    h, t, d = k.shape
    levels = tree.build(k, v, leaf=32//parts)
    with torch.no_grad():
        route = tree.descend(q0, levels[parts.bit_length()-1:], tree.local_start(anchors),
                             method='Recent' if recent else 'Mean', beam=beam)
    device = anchors.device
    # Unavailable previous-block slots are negative on the first block.
    local = ((anchors//128)*128)[:, None]+torch.arange(-128,128,device=device)
    local = local.expand(h, -1, -1)
    old = (route.winners.unsqueeze(-1)*32+torch.arange(32, device=device)).flatten(-2)
    ids = [local, old]
    logs = [k.new_zeros(384)]
    table = [torch.stack((k,v), dim=2)]
    offset = t
    groups = torch.arange(parts, device=device)
    for node, ix in route.rejected:
        size = node.size//parts
        scale = levels[(node.size//32).bit_length()-1]
        x = (ix.unsqueeze(-1)*parts + groups).flatten(-2)
        ids.append(torch.where(x >= 0, x+offset, -1))
        logs.append(k.new_full((x.size(-1),), math.log(size)))
        table.append(torch.stack((scale.k,scale.v), dim=2))
        offset += scale.k.size(1)
    return torch.cat(table, dim=1), torch.cat(ids, dim=-1), torch.cat(logs)


def tiled(z, tile=32, parts=1, recent=False, beam=4):
    """Input [time, heads, 3, d]. Shared cache reads and a separate softmax per query."""
    if z.ndim != 4 or z.shape[2] != 3 or z.shape[0] % 128 or tile < 1 or 128 % tile:
        raise ValueError('require complete 128-byte blocks and tiles dividing the block')
    t, h, _, d = z.shape
    q,k,v = z.transpose(0,1).unbind(2)
    tiles = q.reshape(h, t//tile, tile, d)
    anchors = torch.arange(0,t,tile,device=z.device)
    table, ids, logs = layout(k, v, anchors, tiles[:,:,0], parts, recent, beam)
    key, value = tree.take(table, ids).unbind(-2)
    # All mean cells are strictly older than the previous block. Only local
    # keys need an intra-tile causal mask. No extra current-block summaries.
    j = torch.arange(tile,device=z.device)[:,None] + anchors[:,None,None]
    local = (ids[:,:,:256].unsqueeze(-2) >= 0) & (ids[:,:,:256].unsqueeze(-2) <= j)
    bias = logs.expand(h,t//tile,tile,-1).masked_fill(ids.unsqueeze(-2) < 0,-torch.inf)
    bias[:,:,:,:256].masked_fill_(~local,-torch.inf)
    y = F.scaled_dot_product_attention(tiles, key, value, attn_mask=bias)
    return y.reshape(h,t,d).transpose(0,1).flatten(1)
