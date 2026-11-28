# Scene references for HRI task construction

Apply when constructing or substantially rebuilding a task scene.

1. Inspect the current conversation and project references for a scene photo. A
   supplied photo satisfies the request; do not ask for it again. If none exists,
   request a photo once and continue independent task/control work. When no photo
   is provided, search online for actual comparable room/task setups and primary
   furniture dimensions. Do not block task work indefinitely for an optional photo.
2. Save a reference manifest with source type, available local path or source URL,
   what is visible, supplied measurements, estimated dimensions and deliberate task
   adaptations. If an attachment is visible only in conversation, record that fact
   and its description; do not invent a file path or claim to have archived its pixels.
3. Derive the scene's furniture proportions, materials, palette, lighting, clutter
   and actor placement from the reference. Preserve manipulable 3D geometry and
   physical table/hand/object collisions. A background photograph is insufficient.
4. Fit robot reach and human anatomy to the chosen layout. Explicitly record added
   task equipment, moved chairs, estimated scale and omitted details. A single image
   does not establish metric geometry or a calibrated digital twin.
5. Render a camera view that makes the reference comparison useful, plus manipulation
   views. Check geometry, clearance and data alignment separately from appearance.
   The user retains visual acceptance; incomplete task clips stay out of success review.

H1-03 uses `configs/scenes/h1_03_reference.json` for the dining-room photo supplied
in conversation. Its seated guest, clearing cart and returned/active dishes are task
adaptations. The original photo has not been imported as a texture or collision model.


For seated dining contexts, use actual garment meshes and record their licenses,
morph fitting, skin weights and UV convention. Body coloring is not clothing.
Place chairs, both bodies and task objects together; keep each actor identified in
skin segmentation, current-state observations and contact records. Research dining
action phases before authoring motion and distinguish scripted gestures from
physical utensil acquisition, food transfer and ingestion.

Declare each prop's role before choosing its control model. Per the user's
explicit policy, incidental objects used only in human background actions may be
rigidly attached to a hand with fingers posed in a plausible grasp. This exception
does not apply to robot-held objects or objects whose pickup, return, handover,
support or release contributes to task success. Keep task objects free and physical.
An attachment must be disclosed in the task, oracle, recording and review; exclude
it from physical grasp-retention scores. Preserve collision geometry, identify
prop contacts separately and screen fixed-body overlaps geometrically. Export
parent/local transform and reconstructed current velocity for attached props.
Do not silently attach a failed task grasp or claim an attached prop is dynamically
responsive. Explicit free-contact diagnostics may coexist in a separate mode.

Plan with utensil-tip goals and the entire grasped-hand collision envelope. A fork
tip above the plate does not imply that the wrist or curled fingers clear the
table. Screen the swept motion. When retention is part of the task or a declared free-contact diagnostic, test free-body retention throughout it. Moving
mocap geometry is insufficient evidence of frictional transport: validate actual
contact-surface velocity. If dynamic hand tracking is used, disclose the servo
model and measure its tracking error; never attach or teleport a task-relevant utensil to conceal lost contact. Changing an incidental prop to attached-context mode requires a new explicitly labeled recording, not relabeling old physical evidence. Preserve rejected tests and show dining-context validation
separately from complete robot task success.

Utensil retention is not orientation control: measure grip-center drift, tool-axis
rotation and functional-tip error separately. Reject excessive rotation even when
two fingers retain contact. Distinguish soft-contact solver creep from insufficient
friction or grasp geometry using primary simulator documentation and bounded
comparisons. Record solver settings and keep material coefficients unchanged when
testing numerical accuracy; rerun physical audits and fresh control replay.
