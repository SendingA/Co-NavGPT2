"""Render the three English figure pairs and their manuscript insertion package.

From the project root: python scripts/build_nist_manuscript_figures.py
Requires the existing validation results, the project's firenav environment and Poppler.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import textwrap
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paper_nist_style import configure, OUT
from scripts import paper_nist_heat, paper_nist_smoke, paper_nist_spread
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

FIGURES = [
    ("fig1_heat", "1", "Heat transport in seven NIST/NRC compartment fires.",
     "(a) Mean of the matched probes’ individual peak temperature rises relative to the start of fuel spray. "
     "(b) Peak rise by probe height: probes were averaged within each test at the same height, then the seven tests were weighted equally. "
     "Peaks need not occur simultaneously. Both panels use the same quality-screened probe–test records (n = 399). "
     "The FireWorld thermal profile was fitted only to tests 02 and 03. The seven evaluation tests include repeat conditions at the same facility.", "hamins2006"),
    ("fig2_smoke", "2", "Optical obscuration in the same seven compartment fires.",
     "(a) Mean visible-light transmittance, normalized to a 1 m path, over the common observation window for each near-ceiling beam. "
     "(b) Time of the first of two consecutive 10 s readings at or below 90% transmittance. "
     "Symbols are offset horizontally within each test. Both models predict lower mean transmittance than measured in all seven tests. "
     "FireWorld uses the selected v3 smoke field.", "hamins2006"),
    ("fig3_spread", "3", "Conditional material-front progression along a PMMA panel.",
     "(a) Length of the contiguous activated region along 50 centreline sites at heights of 0.01–2.43 m; "
     "the step plot shows the interval containing the complete front advance. FDS onset is defined by a surface methyl methacrylate mass flux "
     "of at least 1 g m⁻² s⁻¹ sustained for 5 s. FireWorld is driven by the archived FDS wall temperatures. "
     "(b) Segment length divided by transit time, split at a height of 1.245 m. Similar full-line speeds conceal opposite discrepancies on the two segments. "
     "This comparison has no measured front trajectory and is not an independent FireWorld prediction.", "fdsPanelArchive"),
    ("supp_heat_traces", "S1", "Temperature histories at a common upper probe.",
     "The same thermocouple (Tree 1, level 10; height 3.50 m) is shown in each non-fit test. Rise is relative to the reading at the start of fuel spray. "
     "The experiment measures bead temperature, FDS reports a simulated thermocouple, and FireWorld samples local gas temperature. "
     "Shading indicates time outside the common comparison window, not zero temperature rise.", "hamins2006"),
    ("supp_smoke_traces", "S2", "Transmission histories at the seven near-ceiling optical paths.",
     "All panels use the same axes. The dotted line marks 90% transmittance for a 1 m path; it is an optical diagnostic, not a safety threshold. "
     "Measurements above 100% are retained without clipping. Shading denotes time outside the common analysis window: 900 s for tests 08 and 13, "
     "and 1,800 s for the other tests. The FireWorld curves are the v3 optical predictions.", "hamins2006"),
    ("supp_ignition", "S3", "Experimental evidence for material spread and secondary ignition in separate test series.",
     "(a) Material-front speeds at three heights on the Orloff PMMA slab, compared with historical FDS 2.0 results digitized from Liang et al., "
     "Fig. 29. The bars indicate graph-reading uncertainty only, not experimental confidence intervals; no matched FireWorld run exists. "
     "(b) Observed target-rafter ignition in six NIST indoor structure-separation experiments. Two approximate times refer to crib ignition; the repeat "
     "reports only a delay relative to its original trial. No ignition refers only to the observation period. No matched model forecasts are available.", "liang2003,maranghides2022"),
]
REFS = {
    "hamins2006":("Hamins et al., NIST SP 1013-1 (2006), Report of Experimental Results for the International Fire Model Benchmarking and Validation Exercise #3.","https://doi.org/10.6028/NIST.SP.1013-1"),
    "fdsPanelArchive":("Fire Dynamics Simulator validation archive, NIST/NRC Parallel Panels, PMMA 60 kW (2 cm grid); device histories at a pinned revision.","https://github.com/firemodels/out/tree/882194950ce79028ece37ca425642227698654f5/NIST_NRC_Parallel_Panels"),
    "liang2003":("Liang et al., NIST GCR 03-849 (2003), Fig. 29, reproducing the Orloff et al. measurements.","https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=916695#page=123"),
    "maranghides2022":("Maranghides et al., NIST TN 2235 (2022), Table 14 and Section 5.3.","https://doi.org/10.6028/NIST.TN.2235"),
}
BIB = r"""@techreport{hamins2006,
  author={Hamins, Anthony and Maranghides, Alexander and Johnsson, Rik and Donnelly, Michelle and Yang, Jiann and Mulholland, George and Anleitner, Robert L.},
  title={Report of Experimental Results for the International Fire Model Benchmarking and Validation Exercise {\#3}},
  institution={National Institute of Standards and Technology}, number={SP 1013-1}, year={2006}, doi={10.6028/NIST.SP.1013-1}}
@misc{fdsPanelArchive,
  author={{Fire Dynamics Simulator development team}}, title={{NIST/NRC} Parallel Panels: Archived {FDS} Validation Output},
  note={PMMA 60 kW, 2 cm grid; firemodels/out revision 882194950ce79028ece37ca425642227698654f5},
  url={https://github.com/firemodels/out/tree/882194950ce79028ece37ca425642227698654f5/NIST_NRC_Parallel_Panels}}
@techreport{liang2003,
  author={Liang, K. M. and Ma, T. and Quintiere, J. G. and Rouson, D.},
  title={Application of {CFD} Modeling to Room Fire Growth on Walls},
  institution={National Institute of Standards and Technology}, number={GCR 03-849}, year={2003},
  url={https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=916695}}
@techreport{maranghides2022,
  author={Maranghides, Alexander and Nazare, Shonali and Link, Eric and Hoehler, Matthew and Bundy, Matthew and others},
  title={Structure Separation Experiments: Shed Burns without Wind},
  institution={National Institute of Standards and Technology}, number={TN 2235}, year={2022}, doi={10.6028/NIST.TN.2235}}
"""


def tex(text):
    for old,new in [("⁻²",r"$^{-2}$"),("⁻¹",r"$^{-1}$"),("–","--"),("’","'"),("%",r"\%")]:
        text=text.replace(old,new)
    return text


def captions(out):
    plain=[];latex=["% Requires \\usepackage{graphicx}; copy these assets to the manuscript directory.",
        "% For two-column papers use figure* at full text width. Set supplement numbering in the manuscript class.",
        "% Bibliography entries are in references.bib; adjust paths when placing artwork in a subdirectory.\n"]
    for stem,num,title,body,cites in FIGURES:
        plain.append(f"Figure {num}. {title} {body}\nSource(s): "+", ".join(REFS[key][1] for key in cites.split(",")))
        latex += [r"\begin{figure*}[t]",r"  \centering",
            r"  \includegraphics[width=\textwidth]{"+stem+".pdf}",
            r"  \caption{"+tex(title+" "+body)+r" \cite{"+cites+"}}",
            r"  \label{fig:nist-"+stem.replace("_","-")+"}",r"\end{figure*}",""]
    (out/"captions.txt").write_text("\n\n".join(plain)+"\n",encoding="utf-8")
    (out/"manuscript_figures.tex").write_text("\n".join(latex),encoding="utf-8")
    (out/"references.bib").write_text(BIB,encoding="utf-8")


def proof(out):
    """Mounted print proof with live captions; use the original vector PDFs for publication."""
    configure()
    with PdfPages(out/"figure_book.pdf",metadata={"Title":"FireWorld | Manuscript figure proof","CreationDate":None,"ModDate":None}) as pdf:
        for stem,num,title,body,_ in FIGURES:
            with Image.open(out/(stem+".png")) as im:
                ar=im.height/im.width
                picture=im.convert("RGB").resize((1600,round(1600*ar)),Image.Resampling.LANCZOS)
            width=7.65; art_w=7.05; art_h=art_w*ar
            lines=textwrap.wrap(body,width=106)
            bottom=.49+len(lines)*.17
            total=.30+art_h+bottom
            fig=plt.figure(figsize=(width,total))
            ax=fig.add_axes([(.5*(width-art_w))/width,bottom/total,art_w/width,art_h/total])
            ax.imshow(picture,aspect="auto");ax.axis("off")
            fig.text(.04,(bottom-.095)/total,"Figure "+num+".  "+title,ha="left",va="top",size=9,weight="bold")
            fig.text(.04,(bottom-.34)/total,"\n".join(lines),ha="left",va="top",size=8.2,linespacing=1.25)
            pdf.savefig(fig,dpi=220);plt.close(fig)


def check(out):
    checked={}
    for stem,num,*_ in FIGURES:
        p=out/(stem+".pdf")
        def call(*args):
            return subprocess.check_output([*args,str(p)],text=True)
        # pdftotext needs the output filename last; - returns XML without creating a file.
        s=subprocess.check_output(["pdftotext","-bbox",str(p),"-"],text=True)
        root=ET.fromstring(s)
        page=root.findall(".//{*}page"); assert len(page)==1
        pw,ph=[float(page[0].attrib[k]) for k in ("width","height")]
        assert abs(pw/72-7.05)<.002
        words=page[0].findall(".//{*}word")
        assert len(words)>=15
        for w in words:
            x0,y0,x1,y1=map(float,[w.attrib[k] for k in ("xMin","yMin","xMax","yMax")])
            if min(x0,y0)<-.2 or x1>pw+.2 or y1>ph+.2:raise ValueError(f"Page clips {stem} label {w.text}")
        fontrows=call("pdffonts").splitlines()[2:]
        if not fontrows or any(not re.search(r"\byes\s+yes\s+yes\s+\d+\s+\d+\s*$",r) for r in fontrows):
            raise ValueError(f"Nonembedded/non-extractable font: {stem}")
        if len(call("pdfimages","-list").splitlines())!=2:raise ValueError(f"Raster object in vector master {stem}")
        with Image.open(out/(stem+".png")) as im:
            assert abs(im.width-600*pw/72)<=1 and abs(im.height-600*ph/72)<=1
            assert all(abs(v-600)<.1 for v in im.info["dpi"])
            checked[stem]={"nominal_width_in":7.05,"nominal_height_in":round(ph/72,3),"png_pixels":im.size,"dpi":600}
    return checked


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assemble(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    for module in [paper_nist_heat,paper_nist_smoke,paper_nist_spread]:module.build(out)
    captions(out);checks=check(out);proof(out)
    files=[out/(stem+ext) for stem,*_ in FIGURES for ext in (".pdf",".png")]
    files+=sorted((out/"source_data").glob("*.csv"))
    files += [out/k for k in ("figure_book.pdf","captions.txt","manuscript_figures.tex","references.bib")]
    instructions="""FireWorld: manuscript figures

Main text: fig1_heat, fig2_smoke, fig3_spread. Supplement: supp_heat_traces, supp_smoke_traces, supp_ignition.
Use individual vector PDFs in the manuscript; PNGs are 600 dpi at 7.05 inches wide. All plots are English.
figure_book.pdf is a captioned reading proof, not the vector master. The six full-size assets need not be reduced to one column.
Paste the desired figure* environments from manuscript_figures.tex, with the PDF files on the LaTeX graphics search path.
Import references.bib or substitute your manuscript's citation keys. Captions without LaTeX markup are in captions.txt.
CSV data for each drawing are stored in source_data/. The thermal tables use the joint 03+02 profile; smoke uses v3.
Thermal/smoke experiments are paired with models. The PMMA front replay is conditioned on FDS wall temperature.
The historical slab and shed experiments are different test campaigns; do not combine them into a three-way validation.
From an existing FireNav workspace with its validation data, reproduce with python scripts/build_nist_manuscript_figures.py --out NEW_DIRECTORY.
Dependencies: project firenav Python environment with NumPy, Matplotlib, Pillow and project scientific dependencies; Poppler CLI for checking vector masters.
"""
    (out/"READ_ME.txt").write_text(instructions,encoding="utf-8");files.append(out/"READ_ME.txt")
    plot_scripts=[Path(__file__).with_name(name) for name in (
        "build_nist_manuscript_figures.py","paper_nist_style.py","paper_nist_heat.py","paper_nist_smoke.py","paper_nist_spread.py")]
    (out/"manifest.json").write_text(json.dumps({"width_in":7.05,"renderer":matplotlib.__version__,
        "figures":checks,"files":{str(p.relative_to(out)):sha(p) for p in files},
        "scripts":{p.name:sha(p) for p in plot_scripts}},
        indent=2)+"\n")
    files.append(out/"manifest.json")
    # Archive outside the source directory so reruns never include a previous ZIP.
    bundle=out.parent/(out.name+".zip")
    with ZipFile(bundle,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,str(p.relative_to(out)))
        for p in plot_scripts:z.write(p,"scripts/"+p.name)
    with ZipFile(bundle) as z:assert z.testzip() is None
    return bundle


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    print(assemble(parser.parse_args().out))
