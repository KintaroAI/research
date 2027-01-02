// F642 overlay inside cap::Index. The meter is cross-checked separately
// from the original ABI counters. No fields are added to graph nodes.
    enum Meter {
        BASE_OFFERS, BASE_FULL, BASE_EVICTIONS, ELIGIBLE_EDGES, ELIGIBLE_LISTS,
        CHANGED, EDGE_CHECKS, ID_CHECKS, LEG_CHECKS, VICTIM_CHECKS, NUM_METERS
    };
    using Step = std::array<uint64_t, NUM_METERS>;
    static Step& step() {
        static thread_local Step work{};
        return work;
    }

    void store(Id id, unsigned l, Edge edge, Counts& t) {
        Node& node = nodes[id];
        Edge* links = node.links(l);
        unsigned& count = node.count[l];
        unsigned slot = count;
        auto& work = step();
        if (!l && id!=n) ++work[BASE_OFFERS];
        if (count == (l ? 16u : 30u)) {
            // Use the original full-list scan to identify both victims.
            // Keep F639's admission test against the unconditional worst.
            if (!l) ++work[BASE_FULL];
            unsigned alternate = none;
            Edge worst{}, covered{};
            for (unsigned i=0; i<count; ++i) {
                Edge existing = links[i];
                ++t.cache_reads;
                if (!i || closer(worst,existing)) { worst=existing; slot=i; }
                if (l) continue;
                ++work[EDGE_CHECKS];
                if (!(edge.distance < existing.distance)) continue;
                // u->new and new->w must both be shorter than u->w.
                // All selected outgoing links are published by this write.
                const auto& chosen = selected[0];
                for (unsigned j=0; j<chosen.count; ++j) {
                    ++work[ID_CHECKS];
                    if (chosen.edges[j].id!=existing.id) continue;
                    ++work[LEG_CHECKS];
                    if (chosen.edges[j].distance < existing.distance) {
                        ++work[ELIGIBLE_EDGES];
                        if (alternate!=none) ++work[VICTIM_CHECKS];
                        if (alternate==none || closer(covered,existing)) {
                            alternate=i;
                            covered=existing;
                        }
                    }
                    break;
                }
            }
            if (!closer(edge,worst)) return;
            if (!l) ++work[BASE_EVICTIONS];
            if (alternate!=none) {
                ++work[ELIGIBLE_LISTS];
                if (slot!=alternate) ++work[CHANGED];
                slot=alternate;
            }
            ++t.evicted;
        } else {
            ++count;
            ++edges;
            t.bytes_written += sizeof(count) + sizeof(edges);
        }
        links[slot] = edge;
        t.bytes_written += sizeof(Edge);
        ++t.edge_writes;
        if (id != n) ++t.accepted;
    }
