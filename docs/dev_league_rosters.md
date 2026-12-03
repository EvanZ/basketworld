# Training league rosters in the dev UI

Load a checkpoint, expand **Training league rosters** above the self-play buttons,
choose the Player and Opponent teams, and click **Load rosters**. This starts a
fresh game. Click **Self-Play** to watch it, or play interactively as usual.

The roster order, player skills, names, and jersey numbers come from the immutable
`league.json` bundled with that checkpoint. No season is required. The picker
validates the checkpoint's saved league version/checksum, team size, and skill
rules; it does not use later edits to the league library. Both sides may use the
same roster. Policy selection and deterministic/sampled action controls remain
independent of roster selection.

**New Game** keeps the selected teams and skills. **New game with random players**
returns to the checkpoint's normal skill sampling. Loading a different run starts
with normal sampling. A checkpoint without its training league snapshot explains
why league selection is unavailable.

Names and jerseys appear on the court, in player controls, the box score, and the
play-by-play, including Fast Mode and recorded replay states. These dev games do
not update league records or training matchmaking evidence.
