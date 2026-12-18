# Voice test checklist

What to try with Eve on the real robots, by voice. Tick a line when it works by voice, live, and
write down what she actually said when it didn't. Typed commands (the "Type to Eve" box on the
field map) go through the same code, so anything that fails typed will fail spoken too.

Setup: the stack with driving on, the voice tool, the field map open, and a person next to
WALL-E for anything that drives. Say "Eve" or "Reachy" first, except for stop.

## Hearing her and her name

- [ ] "Eve." on its own → "Yes?", and the next sentence works without her name
- [ ] "Hello Eve, what do you see?"
- [ ] "Reachy, what do you see?" (both names work)
- [ ] Talking without her name is ignored (nothing in the transcript replies)
- [ ] Mic off on the field map: she ignores speech; mic on again: she hears

## Finding out what's there

- [ ] "What do you see?" → grouped list ("two bottles and a chair")
- [ ] "List all" → each object with its confidence, most sure first
- [ ] "How many bottles do you see?" / "How many bottles are there?" (Hetvi)
- [ ] "What's closest to you?" (Hetvi)
- [ ] "Where is the chair?" → which side ("on my left") and how far
- [ ] "Which way is the cup?"
- [ ] "Say that again" / "What did you say?" → repeats the last reply

## Driving (person next to WALL-E)

- [x] "Go to the bottle" → going, on my way, success (2026-12-18: 5 cm)
- [x] "Go to the chair" (2026-12-18: 6 cm)
- [ ] "Go to the closest bottle" (Hetvi)
- [ ] Two bottles down, "Go to the bottle" → asks "left or right?"; "the left one" drives there (Hetvi)
- [ ] "What's closest to you?" then "Go to it" (Hetvi)
- [ ] "Where is the cup?" then "Go to that one" (Hetvi)
- [ ] "Come back" → drives back to where the run started (Hetvi)
- [ ] "What are you doing?" while driving → "I'm heading to the bottle"
- [ ] A box put in the way while driving → she says she's going around it (Hetvi)
- [ ] Block Reachy's view of WALL-E while driving → she says she's paused until she sees him (Hetvi)
- [ ] "Go to the giraffe" (not there) → says she doesn't see one and names what she does see

## Stopping (person next to WALL-E)

- [ ] "Stop" with no name, while driving
- [ ] "Never mind" / "Cancel"
- [ ] "Give up" / "Forget it" / "Quit" (added after "give up" was missed live)
- [ ] "Don't go to the bottle" (Hetvi)
- [ ] The field map's Stop button, and Enter in the voice tool's window
- [ ] The big red STOP in the corner, and Esc (also while typing in a box)
- [ ] Pull the audio tunnel mid-drive: the page says reconnecting, STOP and typing still work,
      and she says "I'm back" when it returns
- [ ] "Stop" while Eve is talking, e.g. during the help list: she should cut off and stop WALL-E
- [ ] She says "Stopping" (or reads the help, which has "stop" in it) and doesn't stop herself

## WALL-E's battery

- [ ] "How's WALL-E's battery?" → volts and a rough percent
- [ ] Below 11.2 V she says on her own: "WALL-E's battery is low… about 2 hours until it's full",
      then only every 10 minutes. Write down how long the charge really took, to fix the guess
- [ ] Unplug WALL-E's bridge: after 30 s she says she doesn't know the battery

## Talking with her

- [ ] "Introduce yourself" (Hetvi)
- [ ] "Thank you" (Hetvi)
- [ ] "What can you do?" / "Help" → the six commands
- [ ] Something she doesn't know ("do a dance") → offers help; "yes" reads it
- [ ] "Louder" / "Quieter" / "Volume 50" / "What's your volume?"

## Head movement (later, no one near her head)

Moving her head is off for now. `--gestures` turns on Hetvi's version: a nod when she
understands, a head shake when she can't find something, a glance toward the object, and an
antenna wiggle on arrival. Before using it:

- [ ] Check it with the bridge: the bridge saves her head pose when it starts and goes back
      to it, so a gesture must end where it began (Hetvi's code does restore the pose)
- [ ] Try each gesture once by hand, watching her: nod, shake, look left and right, celebrate
- [ ] Then with --gestures in a normal conversation
- [ ] Ideas: turn her head toward the object she's describing, or follow WALL-E while he drives
      (head_tracker / tag_follow_node already do this, but not together with the floor tag)
