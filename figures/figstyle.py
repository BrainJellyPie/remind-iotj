"""Shared look: Inter, muted print palette, exact text width of the IEEE two-column page (43 picas)."""
import os,json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,to_rgb,to_rgba
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
HERE=os.path.dirname(os.path.abspath(__file__));RES=os.environ.get('REMIND_ROOT',os.path.dirname(HERE))+'/results';W=516/72.27                                  # inches; H may not exceed W*9/21
NAVY,BLUE,BRICK,OCHRE,TEAL,PLUM,SKY,BROWN,INK,GREY,MIST='#1F3A5F','#3A6EA5','#B0392D','#B8801A','#2F7F73','#7B5A8C','#4A8DB5','#8A6239','#20262E','#666E7A','#D9DEE5'
def lighten(c,a): r=np.array(to_rgb(c));return tuple(1-(1-r)*(1-a))
def darken(c,a): return tuple(np.array(to_rgb(c))*(1-a))
def inter_truetype():
    """Inter often comes as .otf, which matplotlib writes into a PDF under the wrong font type.  Make TrueType copies once and use those."""
    import tempfile;from matplotlib import font_manager as fm;from fontTools.ttLib import TTFont,newTable;from fontTools.subset import Subsetter,Options;from fontTools.pens.cu2quPen import Cu2QuPen;from fontTools.pens.ttGlyphPen import TTGlyphPen
    L=fm.fontManager.ttflist;otf=[e for e in L if e.name=='Inter' and e.fname.lower().endswith('.otf')];D=os.path.join(tempfile.gettempdir(),'inter_truetype');os.makedirs(D,exist_ok=True)
    pick=[e for e in otf if os.path.basename(e.fname) in ('Inter-Regular.otf','Inter-Bold.otf','Inter-Italic.otf','Inter-BoldItalic.otf')]
    if not pick: return
    for e in otf: L.remove(e)
    for e in pick:
        q=os.path.join(D,os.path.basename(e.fname)[:-4]+'.ttf')
        if not os.path.exists(q):
            f=TTFont(e.fname);o=Options();o.notdef_outline=True;o.glyph_names=False;o.hinting=False;u=Subsetter(o);u.populate(unicodes=[*range(0x20,0x250),*range(0x2B0,0x400),*range(0x1E00,0x2300)]);u.subset(f);G=f.getGlyphSet();order=f.getGlyphOrder();gl={}
            for n in order: p=TTGlyphPen(G);G[n].draw(Cu2QuPen(p,f['head'].unitsPerEm/2000,reverse_direction=True));gl[n]=p.glyph()
            f['loca']=newTable('loca');g=f['glyf']=newTable('glyf');g.glyphOrder=order;g.glyphs=gl
            for n in order: g[n].recalcBounds(g) if hasattr(g[n],'recalcBounds') else None;f['hmtx'][n]=(f['hmtx'][n][0],getattr(g[n],'xMin',0) or 0)
            m=f['maxp'];m.tableVersion=0x00010000
            for k,v in dict(maxZones=1,maxTwilightPoints=0,maxStorage=0,maxFunctionDefs=0,maxInstructionDefs=0,maxStackElements=0,maxSizeOfInstructions=0,maxComponentElements=0).items(): setattr(m,k,v)
            del f['CFF ']
            if 'VORG' in f: del f['VORG']
            f['post'].formatType=3.;f.sfntVersion='\x00\x01\x00\x00';f.save(q)
        fm.fontManager.addfont(q)
inter_truetype()
BASE=8.
def style(b=BASE):
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Inter','DejaVu Sans'],'mathtext.fontset':'custom','mathtext.rm':'Inter','mathtext.it':'Inter:italic','mathtext.bf':'Inter:bold','mathtext.sf':'Inter','mathtext.cal':'Inter:italic','font.size':b,'axes.titlesize':b+.4,'axes.labelsize':b,'xtick.labelsize':b-.6,'ytick.labelsize':b-.6,'legend.fontsize':b-.4,'axes.linewidth':.6,'axes.edgecolor':'#3B4048','axes.labelcolor':INK,'text.color':INK,'xtick.color':'#3B4048','ytick.color':'#3B4048','xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.,'ytick.major.size':2.,'xtick.major.pad':1.6,'ytick.major.pad':1.5,'axes.labelpad':1.4,'axes.titlepad':2.8,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'legend.handlelength':1.5,'legend.handletextpad':.4,'legend.labelspacing':.25,'legend.borderaxespad':.1,'legend.borderpad':.1,'pdf.fonttype':42,'ps.fonttype':42,'lines.solid_capstyle':'round'})
def canvas(H):
    assert H<=W*9/21+1e-9;f=plt.figure(figsize=(W,H))
    def A(x,y,w,h,**k): return f.add_axes([x/W,y/H,w/W,h/H],**k)
    return f,A
def head(ax,s,t='',dx=-.2,color=INK,weight='normal'):
    """panel letter at dx inches from the left edge of the axes, title at the edge, both on one line"""
    ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx*72,2.6),textcoords='offset points',fontsize=BASE+1,fontweight='bold',color=NAVY,ha='left',va='baseline',annotation_clip=False)
    if t: ax.annotate(t,(0,1),xycoords='axes fraction',xytext=(0,2.6),textcoords='offset points',fontsize=BASE+.3,fontweight=weight,color=color,ha='left',va='baseline',annotation_clip=False)
def grid(ax,a='y'): ax.grid(axis=a,color='#E8EAEE',lw=.5);ax.set_axisbelow(True)
def halo(w=1.6,c='white'): return [pe.withStroke(linewidth=w,foreground=c)]
def save(fig,n):
    os.makedirs(RES+'/figures',exist_ok=True);fig.savefig(f'{RES}/figures/{n}.pdf')
    if os.environ.get('PNG_DIR'): fig.savefig(f'{os.environ["PNG_DIR"]}/{n}.png',dpi=400)
    w,h=fig.get_size_inches();plt.close(fig);print(f'{n}: {w*25.4:.1f} x {h*25.4:.1f} mm, {w/h*9:.1f}:9',flush=True)
