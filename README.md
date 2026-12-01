# Crop Image — Differential BiRefNet + Superposition Prop Extractor (`v6.1`)

Cleanly isolates 2D comic/cel-shaded objects generated in-place inside a room background (`after` vs. empty `before` image) with zero trapped floor slabs, zero interior seam erosion, zero white halos, and zero unsupported cast-shadow puddles.

## Key Techniques

1. **Differential `BiRefNet + Superposition` (`birefnet_superposition.py`):**
   - Runs `ZhengPeng7/BiRefNet` on CUDA over the full `640×480` padded sub-window (`after_patch` vs. `before_patch`).
   - Suppresses pre-existing room architecture at the **connected-component level** (never pixel-wise hole-punching).
   - Anchors foreground components to the superposition diff mask inside the target envelope.
2. **Exterior-Only Ink-Outline Edge Snap (`snap_alpha_to_ink_outline`):**
   - Flood-fills from the patch border so only true exterior fringes are pulled inward onto dark comic ink outlines, protecting interior seams.
3. **Column-Support-Aware Black Shadow Trimmer (`trim_unsupported_black_shadows`):**
   - Strips pitch-black ink floor shadows projecting laterally outside the prop body in the bottom 28% where upper columns have no body mass.
4. **Alpha-Bleed Edge Dilation (`alpha_bleed.py`):**
   - Dilates opaque RGB outward into transparent pixels (`alpha_bleed_pixelfix`) so bilinear filtering in game engines never samples black/white edge halos.

## Quick Usage

```bash
pip install -r requirements.txt
python birefnet_superposition.py --before room_s1.png --after room_with_prop.png --out prop_cutout.png
```
