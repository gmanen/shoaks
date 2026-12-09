---
description: Start a roadmap task by number
argument-hint: <task number>
---
Work on task $ARGUMENTS from ROADMAP.md.

1. Read CLAUDE.md and the task's entry in ROADMAP.md, including its "Done when" criterion.
2. Read the code and tests the task touches.
3. Capture the "before" evidence the task needs (`yarn sim` on seeds 1,2,3 for learning changes,
   `yarn bench` for performance changes).
4. Implement it test-first where it is a bug fix. Keep the diff focused on this task.
5. Run `yarn verify`, then the "after" evidence.
6. Tick the task in ROADMAP.md and open a PR whose description follows the CLAUDE.md checklist.
