# Scene programs and control

## Contract

Astra writes Python inside the existing Program session. Calling the builder
records the components produced by normal Python functions, loops and branches.
The retained program consists of named observations, geometric hypotheses,
relations and open-hand action recipes. The host never replays arbitrary Python
or forwards generated source to Blender. A program can refer to established
objects by name. Pixel references belong to the frame on which they were written.

1. **Compile.** Validate references and action inputs before staging measurements.
   Use the existing atomic RGB-D registration and Blender depth checks. Bind
   names to the resulting track IDs. A failed edit cannot install a partial graph.
2. **Observe.** Keep site coordinates, visible patches, hand-relative predictions
   and proposed solids separate. A missing point need not erase object identity.
   Reproject supplemental patches into current views for inspection. Keep the
   independent contact sample set and collision checks intact.
3. **Evaluate.** Relations describe measured sites or a site relative to an
   estimated volume. Unknown is distinct from false. Action recipes depend on
   their target, parent chain, declared conditions and optional height reference.
   Re-evaluate a derived value when its inputs change. Record what changed.
4. **Act.** Preview on demand. Recheck the proposed action against current
   measurements, both arms and obstacles before one noncontact step. A changed
   dependency cannot silently switch targets. With an unavailable site, request
   a new measurement or review a same-ID replacement. No relation grants contact.
5. **Revise.** After feedback, update the graph before reporting to the next
   program. Retain identity through occlusion. Reject a new binding until the
   author commits a new graph. Never infer a grasp from a commanded closure.

## Acceptance

Use synthetic calibrated observations and the existing offline command tapes.
Check declaration rollback, stale pixels, aliasing, changed relation inputs,
independent branches, identity drift, occlusion, failed poses and no implicit
contact. Check that supplemental surfaces reach the open-view search without
expanding contact rights. Replay stops at the first differing request. Only
a future matched experiment can establish whether Astra uses the interface
or whether it improves task success.
