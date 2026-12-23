"""Example figure: authentic, forged and mask frame of one full-frame and one region forgery (MEVA, CC BY 4.0)."""
import glob, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "../ImageProcessingProject/"
def frame(folder, v, s):
    c = cv2.VideoCapture(glob.glob(f"{D}{folder}/{v}*")[0]); c.set(cv2.CAP_PROP_POS_FRAMES, round(s * c.get(cv2.CAP_PROP_FPS))); ok, f = c.read(); assert ok
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
fig, ax = plt.subplots(2, 3, figsize=(10, 4.1))
for i, (v, s) in enumerate((("v02", 50), ("v04", 30))):
    for j, k in enumerate(("authentic", "manipulated", "masks")):
        im = frame(k, v, s); ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        cv2.imwrite(f"figures/ex_{v}_{k}.jpg", cv2.cvtColor(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
        if not i: ax[i, j].set_title(("Authentic", "Forged", "Mask")[j], fontsize=11)
    ax[i, 0].set_ylabel(("v02, full frame", "v04, region")[i], fontsize=10)
plt.tight_layout(pad=.5); plt.savefig("figures/fig_example.png", dpi=170)
