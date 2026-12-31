# F595 · Supplementary matched reasoning control

This check was specified after inspecting the one-call full English
and soft summary results. The original plan and decision stand.
The source format and the number of reasoning calls changed together.
Give Qwen the same two owner queries on unchanged English A+B.
Keep the actual object slots from A for the same sweep and final
scaffold. Change only the prefix those two questions see. Report
how well the name mixture and highest token from English work,
checking the difference paired by scene. Both costs include writing
two slots. Do not call a position saving a measured speedup.

Use the same 32 pilot scenes, actual frozen model, selected scaffold,
readouts and 128 evaluation scenes as F595. Check that the source
and join concatenate in the intended order and that the English
pilot recovers at least 80% of owners before evaluating. Verify
question slots match the literal wording to >.999 cosine and that
the query does not see the late observation. Preserve all ten main
arms exactly. Collect separate outputs under matched. Compare
to the main soft arm and to unassisted English using the same
paired bootstrap as F595. Repeat results and logits from scratch.
Treat differences as exploratory.
