# Face Recognition Project Plan

Work through these steps in order. Complete and verify one step before moving
to the next. Do not start a step until the user types `next`.

- [x] **1. Check model setup** — Create
  `scripts/check.py` and verify that both pretrained ONNX models load with
  OpenCV. Confirmed by the user on macOS.
- [x] **2. Draw on a test image** — Create
  `scripts/image_demo.py`, open a photo from `data/test/`, and display or save
  an annotated image. Confirmed by the user on macOS.
- [x] **3. Detect faces** — Add
  `scripts/face_utils.py` and `scripts/detect.py`; draw a box around every
  clear face and resize large photos so their longest side is at most 640 px.
  Workspace test detected one face and saved a 575 x 640 result; user approved
  moving on.
- [x] **4. Compare two photos** — Create `scripts/compare.py`; report the
  cosine similarity and same/different result using 0.363 as the starting
  threshold. User confirmed the command flow; the smoke test scored 0.9994
  comparing a photo to a copy of itself, not an independent accuracy test.
- [ ] **5. Enrol Awais (blocked: incorrect photos)** — `scripts/enroll.py`
  requires 10–20 photos of Awais only in `data/known/`. The 20 files currently
  there were consenting volunteers and have been moved with approval to
  `data/test/unknown/`. The existing `data/person.npy` was built from those
  volunteers and is not a valid Awais reference; replace it after correct
  enrollment. A dry run against the same 20 source photos scored 1.0 for each,
  which is expected data leakage, not a valid accuracy test.
- [ ] **6. Recognise faces live (awaiting webcam test)** — Create
  `scripts/live.py`; show `Awais` or `Unknown` and the score on webcam video,
  and quit when `q` is pressed. Re-test after enrollment with Awais-only photos;
  current live results used incorrect enrollment data.
- [ ] **7. Test and tune accuracy** — Record false matches and missed matches
  using separate Awais holdout photos and the volunteer photos in
  `data/test/unknown/`, under different lighting, distances, and angles; tune
  the threshold based on the results.
- [ ] **8. Clean up the project** — Move core code into `src/`, add tests and a
  README, and preserve the behavior verified in earlier steps.
- [ ] **9. Evaluate real-world accuracy** — Test in realistic conditions and
  write a report describing the method, results, and limitations.
- [ ] **10. Add a FastAPI backend** — Expose the agreed recognition
  functionality through a backend API.
- [ ] **11. Build a client app** — Confirm whether the client should be web or
  mobile before implementation.
- [ ] **12. Address privacy and security** — Implement appropriate consent,
  data deletion, and encryption measures.
- [ ] **13. Evaluate liveness detection** — Add and test protections against
  photo spoofing; document known limitations.
- [ ] **14. Prepare deployment and a small pilot** — Define the deployment
  environment, operational safeguards, and pilot evaluation.
- [ ] **15. Review licensing and legal requirements** — Identify applicable
  model, dependency, and use requirements for review with a lawyer.

## Working agreement

- Proceed one step at a time and in the order above. For each step, provide its
  goal, files, small commented code, exact macOS command, and expected result.
- After presenting a step, stop for the user's test output. Continue only when
  the user confirms the step works and types `next`.
- If a step fails, explain the issue simply, make a focused fix, and let the
  user test again. Do not claim a step works until its result is confirmed.
- After each step, briefly explain in plain language what was done and what
  the result means.
- After each completed step, ask one question to check understanding and
  update this checklist.
- Ask before changing libraries, models, or folders.
- Use face photos only when the person has agreed. Never commit `data/`,
  `.venv/`, or `*.npy` files.
