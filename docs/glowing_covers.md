# Glowing covers (experimental)

**Not tested yet.** This is an idea for people who like to try things. If you build it, tell us how it went.

In bed or in a dark room, a cover can be in shadow or shine back a lamp. A cover with small infrared LEDs behind it lights itself. You don't see the light, but headsets that follow their controllers by infrared LEDs should.

The app needs no setting for this. It reads the same pattern, only lit from behind.

## What you need, for one cover

| Part | Amount | Note |
| --- | --- | --- |
| Infrared LED, 5 mm, **850 nm**, wide angle (60° or more) | 4 | 940 nm also works, but cameras see it less well |
| Resistor, 180 ohm | 4 | one for each LED, never shared |
| Battery holder for 2 AAA, with a switch | 1 | wear it on the wrist, not on the tracker |
| Thin wire, solder, heat-shrink tubing | | |

Two AAA batteries should last about a day of play.

## How to build it

1. **Test one LED first.** The long leg is plus. Connect: battery plus → resistor → long leg, short leg → battery minus.
2. Look at it through a phone camera. A weak purple or white glow means that it works. (Some phones filter it out on the back camera, so try the front one.)
3. Do the same for all four. Each LED has its own resistor, and all four sit side by side on the same plus and minus.
4. Cover every bare joint with heat-shrink tubing, so nothing can touch.
5. Put the LEDs behind the white parts of the cover, pointing at the inside of the plastic, at least 5 mm away. A layer of white paper in between spreads the light.
6. Keep the tracker's cameras, buttons, light and USB port free, and let no LED shine into its cameras.

## Will the pattern still be black?

Some black plastic and paint lets infrared through, and then the pattern disappears. Look at the glowing cover through the phone camera in a dark room. Black must stay black. If it doesn't, use paint with real carbon black, or black electrical tape.

## Safety

- You can't see infrared, so your eyes don't protect themselves. Don't look into a bare LED from close by.
- Keep to small 5 mm LEDs and the 180 ohm resistor (about 9 mA each). **Never use infrared floodlights or high-power LEDs near your face.**
- Don't open the tracker, and don't take power from it.
- Don't use loose lithium cells. If anything gets warm, switch it off.
- Not for children, and not for sleeping with the batteries on.
