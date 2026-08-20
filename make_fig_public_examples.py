"""Regenerate the license-free public qualitative panel used in the manuscript."""
from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle


def main() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 3.4), gridspec_kw={"height_ratios": [4, 1.3]})
    titles = ["Supported scene", "Prior-conflict flag", "Conservative reject", "False accept"]
    masks = [
        {(0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(1,2),(2,2)},
        {(0,0),(0,1),(1,1),(1,2),(2,2)},
        {(0,0),(1,0),(0,1),(1,1),(2,1)},
        {(0,0),(1,0),(1,1),(2,1),(2,2),(3,2)},
    ]
    flagged = [
        {(3,0),(3,1),(0,3)},
        {(2,0),(3,0),(2,1),(3,1),(3,2)},
        {(3,0),(3,1)},
        set(),
    ]
    captions = [
        "Supported objects retained;\nunsupported background flagged.",
        "Inserted object is plausible\nbut unsupported by the proxy.",
        "Two supported blocks are\nrejected conservatively.",
        "A small unsupported detail\nshares a proxy-confident block.",
    ]
    for j, ax in enumerate(axes[0]):
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Rectangle((0,0),1,1,facecolor="#e9eef4",edgecolor="black",lw=.6))
        ax.add_patch(Rectangle((0,0),1,.35,facecolor="#a7d3a6",edgecolor="none"))
        ax.add_patch(Circle((.28,.62),.16,facecolor="#f5c56b",edgecolor="black",lw=.5))
        ax.add_patch(Rectangle((.58,.38),.23,.30,facecolor="#769cc6",edgecolor="black",lw=.5))
        if j == 1:
            ax.add_patch(Circle((.82,.78),.09,facecolor="#d76a6a",edgecolor="black",lw=.5))
        if j == 3:
            ax.add_patch(Rectangle((.77,.12),.10,.10,facecolor="#d76a6a",edgecolor="black",lw=.5))
        reject = {(2,2),(3,2)} if j == 2 else set()
        for x in range(4):
            for y in range(4):
                if (x,y) in flagged[j]:
                    face = (.9,.15,.15,.30); hatch = 'xx'
                elif (x,y) in reject:
                    face = (1.0,.55,.1,.32); hatch = '..'
                elif (x,y) in masks[j]:
                    face = (.1,.75,.25,.18); hatch = '///'
                else:
                    face = (.5,.5,.5,.07); hatch = ''
                ax.add_patch(Rectangle((x/4,y/4),.25,.25,facecolor=face,edgecolor=(0,0,0,.38),lw=.35,hatch=hatch))
        ax.set_title(titles[j], fontsize=8, pad=3)
    for j, ax in enumerate(axes[1]):
        ax.axis("off"); ax.text(.5,.78,captions[j],ha="center",va="top",fontsize=7)
    plt.subplots_adjust(left=.01,right=.99,top=.92,bottom=.02,wspace=.06,hspace=.02)
    fig.savefig("fig_public_examples.pdf", bbox_inches="tight")
    fig.savefig("fig_public_examples.png", dpi=220, bbox_inches="tight")
    print("fig_public_examples=PASS")


if __name__ == "__main__":
    main()
