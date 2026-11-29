# Changelog

## 1.1 — 2026-11-29

CBBE 3BA support, sheer variants, Golden Sandals and two new scythes, with fixes for clipping, the sandals and the
halter straps. On [Nexus Mods](https://www.nexusmods.com/skyrimspecialedition/mods/200125) and GitHub: 2K, 4K and 8K
packages and optional PBR add-ons for PG Patcher.

### Fixed

- **Briefs and loincloths clipping with many body presets.** The garments now follow UBE's intimate sliders (labia,
  vulva, clitoris and the mound) as a smooth envelope, and every piece is fitted to body presets as they are actually
  used: all installed UBE presets at weights 0, 50 and 100, mixes of them and each slider at the ends of its range,
  not one slider at a time. Tested on every installed UBE preset at weights 0, 50 and 100 (296 samples): skin comes
  through only the briefs (also worn under the Loincloth with Briefs), on one preset and less than 0.3 units deep
  (about 4 mm); no other piece lets it through (1.0: the briefs let it through on 72 of 100 presets, up to 2.3 deep).
  Details in [docs/QA.md](docs/QA.md).
- **Three of UBE's own sliders were missing from the 1.0 packages** (FitnessDetails_2.0, Hip_narrow and Skinny2.0):
  the public packages are now built from UBE's own slider sets. With presets that use them, 1.0 pieces let the hips
  and waist through, and the Wrap's body changed shape when worn. Rebuild every Sun Dancer project in BodySlide after
  updating.
- The Wrap's skin under the cups, the cup fringe, the Navel Charm and the Sandals (claw toenails) are fitted the same
  way.
- **The feet floated over the Sandals' soles** in game (the heel lifted off the sole, a step under the arch, the sole
  hanging below the toes): each sole is now a footbed that lies under the whole sole of the foot (heel, ball and toe
  pads, rising a little under the arch) and bends with the foot and the toes. In the walk, run and idle animations
  tested, the gap between foot and sole stays around 0.03 and under 0.14 for 95% of the parts that rest on it (1.0:
  up to 0.9). The character no longer looks lifted: the high-heels offset is exactly the height of the sole under
  the foot, so the shod foot stands where the bare foot would (1.0 lifted her 0.3 while its sole sank below the foot).
- **The loincloth's back panel hung crooked** when the hips tilted (the idles that shift the weight to one leg): in
  their own plane the panels now hang by gravity instead of turning with the pelvis.
- **The Wrap's halter straps did not meet the cups.** Each strap stopped just above the cup's top corner, butted
  against its rim; on the Sheer Wrap (no rim) its rounded end hung over the skin a little above the cup. The straps
  now run down onto the cups' top corners, lie on the cups and are fastened there by a small gold sun clasp with an
  amber bead (twelve rays, covering the strap's end and the corner's tip); over the cup they take the cup's own
  weights and BodySlide data, so strap and cup move together for every body and pose (UBE, CBBE 3BA, Wrap and Sheer
  Wrap).

### Added

- **CBBE 3BA version.** The installer (FOMOD) installs the CBBE 3BA meshes for the base game's human and elf races
  and, as an option recommended when UBE 2.0 is active, the UBE patch ("[Tinesh] Sun Dancer UBE patch.esp") with the
  UBE meshes for the UBE races. BodySlide groups "Sun Dancer 3BA" (also in "3BA" and "CBBE") and "Sun Dancer".
- **Sheer variants:** Sheer Wrap, Sheer Loincloth with Briefs, Sheer Loincloth without Briefs and Sheer Briefs, in
  fine, clearly translucent linen gauze; trims, leather and gold stay as they are, and the Sheer Briefs keep a lined
  gusset.
- **Golden Sandals:** the Sandals' design with polished gold straps and a brushed gold sole; a separate item in the
  same slot (the leather Sandals stay as they are). Forged from leather, leather strips and two gold ingots.
- **Sun Scythe:** the Eclipse Scythe's twin in white pearl enamel with a polished silver edge, a pale sunstone disc
  and a white-gold glow, with the Dawn Brand enchantment (Solar Flare, Corona, and Radiance: one hit in four returns
  some of the target's health to the wielder). Forged from steel, silver and gold.
- **Golden Sun Scythe:** the Sun Scythe's design in gold, as the Golden Sandals are the Sandals': a polished gold
  blade with a bright pale-gold edge and its filigree engraved, a brushed gold haft and gold grips; the sunstone disc,
  the white-gold glow, the stats and the Dawn Brand are the Sun Scythe's. A separate weapon (the Sun Scythe stays as
  it is), forged from steel, gold and fire salts.

### Changed

- The briefs match the loincloth: the panels' embroidered border on every edge, a small embroidered sun in front, a
  rising sun at the middle of the waistband, and sun medallions at the hips (the belt's coin) with a hanging coin.
- **The briefs are now a thong** (all of them: Briefs, Loincloth with Briefs and their sheer versions, UBE and CBBE
  3BA): behind, the embroidered waistband runs from hip medallion to hip medallion and, under the rising sun, a small
  V narrows into an embroidered string; the front is unchanged.
- **Gold halter and gold belt.** The Wrap's halter straps and their knot are polished gold like the jewellery (they
  were dark leather), and the loincloth's hip belt is a gold girdle engraved like the armlets (a middle ridge,
  sun-ray chevrons and a fine line along each edge, on lightly worn gold), on every Wrap and Loincloth version. The
  Wrap's underbust band (the strap round the back, with the clasp) is engraved gold the same way. The shapes, weights
  and physics are unchanged.
- The plugin is now "[Tinesh] Sun Dancer.esp" for CBBE 3BA (master: Skyrim.esm) plus the UBE patch; the items keep
  their form IDs, so saves and console codes carry over. **Upgrading from 1.0 with UBE:** install the UBE option of
  the installer, and rebuild in BodySlide.
- The packages are .zip archives (1.0: .7z) and the main packages install through the installer; the PBR add-ons
  cover the new scythes.

## 1.0 — 2026-11-22

First release, on [Nexus Mods](https://www.nexusmods.com/skyrimspecialedition/mods/200125) and GitHub: 2K, 4K and 8K
packages and optional PBR add-ons for PG Patcher.

- Eleven light armor pieces made for UBE 2.0: Wrap, Loincloth with Briefs, Loincloth without Briefs and Briefs
  (slot 52, one replaces the other), Sandals, Bracelets, Armlets, Arm Veils, Collar, Circlet and Navel Charm.
- SMP cloth physics (FSMP) for the loincloth panels and the arm veils.
- BodySlide group "Sun Dancer" with UBE's own body, hands and feet sliders and Build Morphs support.
- Eclipse Scythe, two-handed, with the Eclipse Brand enchantment (Solar Flare, Corona and Umbra).
- Forge recipes without perks and tempering recipes; ESL-flagged plugin that only adds new records.
