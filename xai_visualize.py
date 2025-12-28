import os, glob, json, numpy as np, matplotlib.pyplot as plt
os.makedirs("runs/xai/plots", exist_ok=True)

files = sorted(glob.glob("runs/xai/*.json"))
if not files:
 print("No XAI files found in runs/xai. Run evaluation first.")
 raise SystemExit(1)

def to_arr(x):
 if x is None: return None
 if isinstance(x, dict): return x
 try:
     return np.array(x)
 except Exception:
     return np.array(str(x))

summary = []
for i,f in enumerate(files):
 j = json.load(open(f))
 sal = to_arr(j.get("saliency"))
 ig  = to_arr(j.get("integrated_gradients"))
 lime = j.get("lime_contributions")
 shapv = to_arr(j.get("shap"))
 chosen = j.get("chosen_action")
 summary.append((f, sal, ig, lime, shapv, chosen))

# Print quick numeric checks for first 6 files
print("Showing quick checks for up to 6 XAI files:")
for (f,sal,ig,lime,shapv,chosen) in summary[:6]:
 print("File:", os.path.basename(f))
 if isinstance(sal, np.ndarray):
     print("  sal: len", sal.size, "mean", float(np.nanmean(sal)))
 else:
     print("  sal:", sal)
 if isinstance(ig, np.ndarray):
     print("  ig:  len", ig.size, "mean", float(np.nanmean(ig)))
 else:
     print("  ig:", ig)
 if isinstance(shapv, np.ndarray):
     print("  shap: shape", shapv.shape, "mean", float(np.nanmean(shapv)))
 else:
     print("  shap:", type(shapv).__name__)
 print("  chosen action:", chosen)
 print()

# Make plots for the first N files
N= min(6, len(summary))
for idx in range(N):
 f,sal,ig,lime,shapv,chosen = summary[idx]
 base = os.path.basename(f).replace('.json','')
 fig, axs = plt.subplots(1,3, figsize=(14,3))
 # saliency bar
 if isinstance(sal, np.ndarray):
     axs[0].bar(np.arange(sal.size), sal)
     axs[0].set_title("Saliency (abs grad)")
     axs[0].set_xlabel("Feature index")
 else:
     axs[0].text(0.1,0.5,str(sal))
     axs[0].set_title("Saliency")
 # IG bar
 if isinstance(ig, np.ndarray):
     igv = ig if ig.ndim==1 else ig.ravel()
     axs[1].bar(np.arange(igv.size), igv)
     axs[1].set_title("Integrated Gradients")
 else:
     axs[1].text(0.1,0.5,str(ig))
     axs[1].set_title("IG")
 # SHAP heatmap or text
 if isinstance(shapv, np.ndarray):
     # shapv expected shape (num_actions, D)
     if shapv.ndim==2:
         im = axs[2].imshow(shapv, aspect='auto', cmap='seismic')
         axs[2].set_title("SHAP (actions x features)")
         plt.colorbar(im, ax=axs[2], orientation='vertical', fraction=0.046)
     else:
         axs[2].bar(np.arange(shapv.size), shapv.ravel())
         axs[2].set_title("SHAP (flat)")
 else:
     axs[2].text(0.1,0.5,str(shapv))
     axs[2].set_title("SHAP")
 for a in axs:
     a.set_ylim(auto=True)
 plt.suptitle(base)
 out = os.path.join("runs","xai","plots", base + ".png")
 plt.tight_layout()
 plt.savefig(out)
 plt.close(fig)
 print("Saved plot:", out)

print("Done. Open runs/xai/plots/*.png to see the visualizations.")
