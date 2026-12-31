# Walkthrough

From an MRI scan to a finished motion of the simulated robot and a saved report, in 3D Slicer. `make demo` performs the same steps by itself.

CortexNav is research software, not a medical device. The camera and the robot are simulated.

![The finished workflow in 3D Slicer: the panel on the left, the workcell and pointer ray in 3D, and the target in three slices](../artifacts/evidence/demo_slicer.png)

## Before you start

```bash
make bootstrap    # once
make fixtures     # the synthetic phantom images
```

Then start the service, the simulated robot and Slicer, each in its own terminal. `--data-root` names a folder that images may be imported from; repeat it for your own data.

```bash
bash scripts/verify/in_env.sh cortexnav serve --data-root fixtures/generated
make robot-up     # the simulated robot, MoveIt and the bridge
make slicer-up    # 3D Slicer with the CortexNav module
```

`make down` stops what these started.

The module opens with four states at the top that stay in view: **Registration**, **Tracking**, **Robot** and **Plan**. Each has a word and an icon, and the reason is in its tooltip. The sections below them follow the workflow. A button that cannot be used says why in its tooltip.

## 1. Project and import

1. In **Project**, enter a name and create the project.
2. In **Import**, choose `fixtures/generated/phantom_default/observation/images/phantom_t1.nii.gz`, or a folder with one classic MRI DICOM series. The path must lie in a folder the service may read.

The slices show the image in its own geometry. If an import is refused, the message names what is wrong with the file, for example a missing slice or a header without a unit. Nothing is guessed.

## 2. Register the image to the phantom

1. In **Register**, choose a landmark of the phantom, press **Place fiducial** and click near its marker in a slice. With refinement on, the point moves to the centre of the marker.
2. Repeat for at least six fiducials that are spread out; three is the mathematical minimum and gives no useful check.
3. Mark two or three of them as **evaluation**. They take no part in the fit and give an independent error.
4. Press **Register fiducials**.

Read the error at the evaluation points, not the residual of the fit. The residual says how well the fitted points agree with each other; it can be small while the error at the target is not.

A second contrast of the same phantom can be imported and aligned to the first. The comparison table and the overlays show the image before and after.

## 3. Choose the target

Press **Place target** and click in a slice. The selected target is cyan, and so is the pointer's ray later. A target may be placed before or after registering. Moving it makes a plan to it invalid.

## 4. Track

In **Track**, choose the simulated camera and press **Start tracking**. The camera image shows the detected markers. The table lists every transform of the chain with its source, its age and whether it is valid.

Try **Cover markers**. Tracking stops being current within a quarter of a second, the chain breaks visibly, and planning is refused until the markers are seen again. **Move phantom** shifts the phantom, and the target follows it into the robot's frame.

<img src="images/frame-chain.png" width="412" alt="The camera image with the detected board, above the table of transforms with source, age and validity">

## 5. Plan

In **Plan**, press **Plan approach**. The approach ends 50 mm from the surface with the pointer aimed at the target. If the planner finds no way, or an input is not good enough, the message says which input and what to do.

A plan belongs to the inputs it was made from. Change the target, the registration, the calibration or the scene, or move the phantom by more than 2 mm or 1 degree, and the plan is marked invalidated with the reason. It cannot be executed; plan again.

<img src="images/stale-plan-refused.png" width="430" alt="The panel says that the plan is no longer valid because the phantom moved 27.19 mm, with limits of 2 mm and 1 degree">

## 6. Execute

Press **Execute plan**. The state follows what the bridge reports, not what was asked for. **Stop robot** works at any time, and the panel shows the stop as done only when the bridge has acknowledged it and the joints are at rest.

If tracking is lost during the motion, the robot stops. If the bridge or the service is lost, the motion is shown as unknown until its real end has been confirmed, and it is never resumed.

## 7. Report

In **Results**, press **Generate report**. The report lists the registrations, their errors, the inputs and the versions, as HTML, Markdown and CSV. **Export report** copies it out of the project.

Close Slicer and the service, start them again and open the project: every result is there with its history, and tracking and the robot are off until you start them.

## When something goes wrong

| What you see | What to do |
|---|---|
| The service is not reachable | Start it with `cortexnav serve`; the module reconnects by itself |
| Robot not connected | `make robot-up`, and wait until the state reads ready |
| Tracking is stale although the camera runs | The machine is too busy to deliver a frame every 250 ms; close other heavy programs |
| A plan is refused | The reasons name every input that is not valid, in the order of the chain |
| A job failed or was interrupted | Its log is in **Results**; run it again from there |

`cortexnav doctor` checks the installation. [Scope and roadmap](roadmap.md) says what is covered today and what comes next.
