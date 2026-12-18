# Demo items for the website

A running list. Add to it as we go. **Status:** ✅ done and filmed · 🟢 works, not filmed yet ·
🟡 needs a change first · 💡 idea.

Each demo says what to show and what has to be true for it to work. Before you film:
- Charge WALL-E (below about 11.2 V he gets unreliable).
- Wake Reachy with the normal wake-up (see docs/handoff.md).
- Get a person ready next to WALL-E.

## 1. The blind test: drive WALL-E knowing nothing 🟢

**The idea.** Someone sits with their back to Eve and WALL-E. They don't know Eve's commands or
what objects are in the room. All they're told is "her name is Eve". Using only their voice,
they have to get WALL-E to drive to something. If they can, Eve's commands are short and
complete enough to find without being told. Every point where they get stuck is a gap to fix.

**What they should be able to do, and what Eve does now:**

| Step | They say | Eve | Status |
|---|---|---|---|
| Get her attention | "Eve?" / "Hello Eve" / "Reachy" | "Yes?" | ✅ |
| Find out what she can do | "What can you do?" / "Help" | The six commands below | ✅ |
| Find out what's there | "What do you see?" | "I see two bottles and a chair." | ✅ |
| Find out where something is | "Where is the chair?" / "Which way is it?" | "The chair is on my left, 1.4 metres from the robot." | ✅ |
| Pick one of two | "Go to the bottle" (two bottles) | "I see two bottles. Left or right?" | ✅ (Hetvi) |
| Drive | "Go to the bottle" | "Going to the bottle." … "On my way." … "Success!" | ✅ |
| Follow up | "Go to it" / "Where is that?" | Remembers the last object for 12 s | ✅ (Hetvi) |
| Check progress | "What are you doing?" | "I'm heading to the bottle." | ✅ |
| Hear it again | "Say that again" / "What did you say?" | Repeats her last reply | ✅ |
| Stop | "Stop" / "never mind" / "give up" / "don't go" | Stops, no name needed | ✅ ("give up" was missed in a live test on 2026-12-18) |
| Get unstuck | anything else | "Sorry, I didn't catch that. Do you want to hear what I can do?" Then "yes" reads the list | ✅ |

Still to try with a real person: write down every phrase they use that Eve doesn't understand, and
add it here.

**Eve's command set should be no more than this** (what the help reply says):
1. What do you see?
2. Go to the *object*.
3. Where is the *object*?
4. What are you doing?
5. Stop.
6. Help / what can you do?

Everything else (list all, how many, closest, come back, louder/quieter, introduce yourself) is
extra. It works when said, but it isn't in the short help, so the help stays short enough to
remember after one hearing.

**How to film it:** one wide shot with the person, Eve and WALL-E in view, and the field map's
transcript strip as an inset. Show one full run without cuts. Write down every place they got
stuck: those are the next fixes.

## 2. Drive to a named object by voice 🟢

"Reachy, go to the bottle". Eve says "Going to the bottle", "On my way", then "Success! The
robot made it to the bottle, 5 cm from it." Tested 2026-12-18: bottle 5 cm and chair 6 cm.

## 3. Type to Eve on the field map 🟢

The same commands, typed in the transcript strip ("Type to Reachy…"), with the quick buttons
See? and List all, and the Mic on/off switch. For noisy rooms, or a person who can't speak.

## 4. How sure is she? 🟢

"List all": every object with its confidence, most sure first. Good next to the camera view
to show a borderline object (near the 45% cut-off) coming and going.

## 5. Volume by voice and slider 🟢

"Louder", "quieter", "volume 50", or the slider in the strip.

## 6. Live transcript on the field map 🟢

The strip in the corner shows what was heard and said, and can be resized. Use it as the
inset in the other videos.

## 7. Head follows WALL-E ✅

The head-tracking video from 2026-12-11 (tag_follow_node).

## 8. Full loop around two bottles ✅

drive_loop.py, 8 of 8 waypoints, 46 s (2026-12-09).

## 9. Obstacle avoidance by voice 🟡 (to test)

Say "Eve, go to the bottle", then put a box in WALL-E's path while he drives. He should stop,
plan around it and still reach the bottle. Eve should say she's going around an obstacle, and
"what are you doing?" should say so too. Also try a box that's already there before he starts.
Person next to WALL-E. Not tested yet with voice; the planner's obstacle handling worked in the
loop runs.

## 10. Giving up on a task by voice 🟡 (to test)

Start a drive ("Eve, go to the chair"), then partway there say "give up", "never mind",
"forget it" or "don't go to the chair". WALL-E should stop where he is and Eve should say she
won't go. Then give her a new goal to show she's ready again. "Give up" didn't stop him in the
2026-12-18 test; it's fixed in the code but not yet tried live.

## Ideas 💡

- **Come back home**: "Eve, come back" drives WALL-E to where the run started (in Hetvi's branch).
- **Closest object**: "What's closest to you?" then "go to it" (in Hetvi's branch).
- **Eve's gestures**: a nod when she understands, a head shake when she can't find something,
  an antenna wiggle on arrival (in Hetvi's branch; she needs an off switch first).

## Reminders

- Mention Davis's new battery and how it performs in the docs (write down what it lasted and
  the voltage readings when we test with it).
