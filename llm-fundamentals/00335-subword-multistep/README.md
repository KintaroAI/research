# F335 · Can the tree correct errors as they accumulate?

**Planned** · [Plan](../tasks/00323-subword-multistep.md)

Repeat the stronger [F324](../00324-subword-deepcopy/README.md)
continuation at 256 subwords with the same 1,024-byte root. Keep the
text losses and move half the packet loss from immediate children to
the descendants generated several steps later. Compare clean subword
readback, intact passages and a simple alternative of saving two or
four shorter messages.
