import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL1=88/25.4; COL2=180/25.4     # A&A column widths (inch)
def setup():
    plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"mathtext.fontset":"dejavuserif","font.size":8,"axes.labelsize":8,"axes.titlesize":8,
        "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":6.5,"axes.linewidth":0.6,"xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
        "xtick.major.width":0.6,"ytick.major.width":0.6,"lines.linewidth":1.0,"savefig.dpi":300,"figure.dpi":150,"pdf.fonttype":42})
def save(fig,name,outdir="figs"):
    import os; os.makedirs(outdir,exist_ok=True)
    fig.savefig(f"{outdir}/{name}.pdf",bbox_inches="tight"); fig.savefig(f"{outdir}/{name}.png",bbox_inches="tight",dpi=200)
