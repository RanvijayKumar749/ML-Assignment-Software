import tkinter as tk
from tkinter import ttk, messagebox
import math
from collections import Counter
from pathlib import Path

APP = Path(__file__).resolve().parent
ASSETS = APP / 'assets'

# Theme
BG = '#f4f7fb'
CARD = '#ffffff'
NAVY = '#10243e'
BLUE = '#2d6cdf'
BLUE2 = '#5a8dee'
TEXT = '#172033'
MUTED = '#667085'
BORDER = '#dbe2ea'
GREEN = '#18794e'
RED = '#b42318'

FONT = 'Helvetica'

# Math helpers 
def classification_metrics(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError('Actual and Predicted must have the same non-zero length.')
    classes = list(dict.fromkeys(actual + predicted))
    correct = sum(a == p for a, p in zip(actual, predicted))
    result = {}
    for c in classes:
        tp = sum(a == c and p == c for a, p in zip(actual, predicted))
        fp = sum(a != c and p == c for a, p in zip(actual, predicted))
        fn = sum(a == c and p != c for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        result[c] = (tp, fp, fn, precision, recall)
    return correct / len(actual), result


def linear_regression(x, y, px):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError('X and Y must have the same length and contain at least 2 values.')
    xm, ym = sum(x) / len(x), sum(y) / len(y)
    den = sum((v - xm) ** 2 for v in x)
    if den == 0:
        raise ValueError('X values must not all be equal.')
    m = sum((a-xm)*(b-ym) for a,b in zip(x,y)) / den
    b = ym - m*xm
    return m, b, b + m*px


def euclid(a,b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def centroid(points):
    return (sum(p[0] for p in points)/len(points), sum(p[1] for p in points)/len(points))


def kmeans(points, c1, c2, max_iter=30):
    history=[]
    for _ in range(max_iter):
        clusters={1:[],2:[]}; assignments={}; distances={}
        for name,p in points.items():
            d1,d2=euclid(p,c1),euclid(p,c2)
            k=1 if d1<=d2 else 2
            clusters[k].append(p); assignments[name]=k; distances[name]=(d1,d2)
        nc1=centroid(clusters[1]); nc2=centroid(clusters[2])
        history.append((assignments, distances, c1, c2, nc1, nc2))
        if nc1==c1 and nc2==c2:
            break
        c1,c2=nc1,nc2
    return history, c1, c2


def entropy(labels):
    n=len(labels)
    if not n: return 0
    counts=Counter(labels)
    return -sum((c/n)*math.log2(c/n) for c in counts.values())


def info_gain(rows, idx):
    base=entropy([r[-1] for r in rows])
    groups={}
    for r in rows: groups.setdefault(r[idx],[]).append(r[-1])
    weighted=sum(len(v)/len(rows)*entropy(v) for v in groups.values())
    return base-weighted, base, groups

# GUI 
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Machine Learning Project | B.P. Mandal College of Engineering')
        self.geometry('1180x760')
        self.minsize(980,680)
        self.configure(bg=BG)
        self.frames=[]
        self.logo_frames=[]
        self.after(50, self.welcome)

    def clear(self):
        for w in self.winfo_children(): w.destroy()

    def natural_bg(self, canvas, width, height):
        # Soft technical network background drawn without external packages.
        canvas.create_rectangle(0,0,width,height,fill=NAVY,outline='')
        pts=[]
        for i in range(12):
            x=40+(i*97)%max(100,width-80)
            y=60+(i*61)%max(100,height-100)
            pts.append((x,y))
        for i,(x,y) in enumerate(pts):
            for j in range(i+1,len(pts)):
                x2,y2=pts[j]
                if abs(x-x2)<360 and abs(y-y2)<230:
                    canvas.create_line(x,y,x2,y2,fill='#294666',width=1)
        for x,y in pts:
            canvas.create_oval(x-4,y-4,x+4,y+4,fill=BLUE2,outline='')
            canvas.create_oval(x-9,y-9,x+9,y+9,outline='#315678')

    def load_logo_frames(self):
        self.logo_frames=[]
        for i in range(11):
            p=ASSETS/f'logo_frame_{i:02d}.png'
            if p.exists():
                self.logo_frames.append(tk.PhotoImage(file=str(p)))
        if not self.logo_frames:
            p=ASSETS/'logo.png'
            if p.exists(): self.logo_frames=[tk.PhotoImage(file=str(p))]

    def welcome(self):
        self.clear()
        self.load_logo_frames()
        c=tk.Canvas(self,bg=NAVY,highlightthickness=0)
        c.pack(fill='both',expand=True)
        self.natural_bg(c,1180,760)
        c.bind('<Configure>', lambda e: None)

        # central glass-like panel
        panel=c.create_rectangle(150,55,1030,705,fill='#0e2037',outline='#31506e',width=2)
        c.create_text(590,92,text='B.P. MANDAL COLLEGE OF ENGINEERING',fill='white',font=(FONT,23,'bold'))
        c.create_text(590,122,text='MADHEPURA, BIHAR',fill='#b9c9dc',font=(FONT,12))

        if self.logo_frames:
            self.logo_item=c.create_image(590,270,image=self.logo_frames[0])
        else:
            self.logo_item=None
        c.create_text(590,405,text='DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING',fill='white',font=(FONT,15,'bold'))
        c.create_text(590,442,text='Machine Learning Project',fill='#a9c7ef',font=(FONT,18,'bold'))
        c.create_text(590,482,text='Presented to',fill='#9eb0c5',font=(FONT,10))
        c.create_text(590,505,text='Prof. Ehtshamoul Haque',fill='white',font=(FONT,14,'bold'))
        c.create_text(590,548,text='Submitted by  •  Ranvijay Kumar',fill='white',font=(FONT,12,'bold'))
        c.create_text(590,571,text='Reg. No. 23105128004   |   Batch 2023–27',fill='#b9c9dc',font=(FONT,11))
        c.create_text(590,625,text='Guest User • Interactive ML Problem Solver',fill='#8298b0',font=(FONT,10))

        btn=tk.Button(self,text='View Projects  →',command=self.projects,bg=BLUE,fg='black',activebackground='#1f59bc',activeforeground='black',font=(FONT,11,'bold'),bd=0,padx=18,pady=9,cursor='hand2')
        self.view_btn=btn
        c.create_window(920,655,window=btn)
        self.after(120,self.animate_logo,0)

    def animate_logo(self,i):
        if not self.logo_frames or not self.logo_item: return
        self.logo_frames[i % len(self.logo_frames)]
        # First frames are deliberately blurred; sharp details emerge gradually.
        self.canvas_logo_image=self.logo_frames[i]
        # locate current canvas among children
        for w in self.winfo_children():
            if isinstance(w,tk.Canvas):
                w.itemconfig(self.logo_item,image=self.canvas_logo_image)
                break
        if i < len(self.logo_frames)-1:
            self.after(150,self.animate_logo,i+1)

    def topbar(self,parent,title):
        bar=tk.Frame(parent,bg=CARD,height=66,highlightbackground=BORDER,highlightthickness=1)
        bar.pack(fill='x')
        tk.Label(bar,text=title,bg=CARD,fg=TEXT,font=(FONT,17,'bold')).pack(side='left',padx=22,pady=18)
        tk.Label(bar,text='Guest User',bg=CARD,fg=MUTED,font=(FONT,10)).pack(side='right',padx=22)
        return bar

    def projects(self):
        self.clear()
        outer=tk.Frame(self,bg=BG); outer.pack(fill='both',expand=True)
        self.topbar(outer,'Machine Learning Project • View Projects')
        body=tk.Frame(outer,bg=BG); body.pack(fill='both',expand=True,padx=25,pady=20)
        tk.Label(body,text='Select a question',bg=BG,fg=TEXT,font=(FONT,21,'bold')).pack(anchor='w')
        tk.Label(body,text='Each project opens with the assignment example values. Edit them and calculate again.',bg=BG,fg=MUTED,font=(FONT,10)).pack(anchor='w',pady=(4,18))
        grid=tk.Frame(body,bg=BG); grid.pack(fill='both',expand=True)
        cards=[
            ('Q1','Classification Metrics','Accuracy • Precision • Recall',self.q1),
            ('Q2','Linear Regression','Slope • Intercept • Prediction • Graph',self.q2),
            ('Q2.1','PCA (OR)','Covariance • Eigenvalues • 2D PCA',self.pca),
            ('Q3','K-Means Clustering','Personalized centroids • Iterations',self.q3),
            ('Q4','Information Gain','Entropy • Attribute gain • Root',self.q4),
            ('Q4.1','Naive Bayes','Loan purchase prediction',self.q41),
            ('Q5','Bayesian Network','Joint event probability',self.q5),
        ]
        for i,(num,title,sub,cmd) in enumerate(cards):
            card=tk.Frame(grid,bg=CARD,highlightbackground=BORDER,highlightthickness=1)
            card.grid(row=i//2,column=i%2,sticky='nsew',padx=7,pady=7)
            grid.grid_columnconfigure(i%2,weight=1); grid.grid_rowconfigure(i//2,weight=1)
            tk.Label(card,text=num,bg=BLUE,fg='white',font=(FONT,10,'bold'),padx=8,pady=4).pack(anchor='w',padx=15,pady=(15,9))
            tk.Label(card,text=title,bg=CARD,fg=TEXT,font=(FONT,14,'bold')).pack(anchor='w',padx=15)
            tk.Label(card,text=sub,bg=CARD,fg=MUTED,font=(FONT,10)).pack(anchor='w',padx=15,pady=(5,12))
            tk.Button(card,text='Open →',command=cmd,bg='#edf3ff',fg=BLUE,bd=0,font=(FONT,10,'bold'),cursor='hand2').pack(anchor='e',padx=15,pady=(0,15))
        tk.Button(body,text='← Back to Welcome',command=self.welcome,bd=0,bg=BG,fg=MUTED,font=(FONT,10)).pack(anchor='w',pady=8)

    def page(self,title,subtitle):
        self.clear()
        outer=tk.Frame(self,bg=BG); outer.pack(fill='both',expand=True)
        self.topbar(outer,title)
        body=tk.Frame(outer,bg=BG); body.pack(fill='both',expand=True,padx=24,pady=18)
        tk.Label(body,text=subtitle,bg=BG,fg=MUTED,font=(FONT,10)).pack(anchor='w',pady=(0,12))
        tk.Button(body,text='← Projects',command=self.projects,bd=0,bg=BG,fg=BLUE,font=(FONT,10,'bold')).pack(anchor='w')
        return body

    def output(self,parent):
        box=tk.Text(parent,height=14,bg='#fbfcfe',fg=TEXT,relief='flat',bd=0,font=('Courier',10),wrap='word')
        box.pack(fill='both',expand=True,pady=10)
        return box

    def q1(self):
        body=self.page('Q1 • Classification Metrics','Step-wise solution. Edit the Actual/Predicted values, then Calculate.')
        left=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); left.pack(side='left',fill='both',expand=True,padx=(0,10))
        right=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); right.pack(side='right',fill='both',expand=True,padx=(10,0))
        tk.Label(left,text='Editable example data',bg=CARD,fg=TEXT,font=(FONT,12,'bold')).pack(anchor='w',padx=15,pady=12)
        a=tk.Entry(left); a.pack(fill='x',padx=15); a.insert(0,'Dog,Dog,Dog,Dog,Dog,Cat,Cat,Cat,Cat,Cat,Lion,Lion,Lion,Lion,Lion')
        p=tk.Entry(left); p.pack(fill='x',padx=15,pady=8); p.insert(0,'Dog,Dog,Dog,Cat,Lion,Dog,Cat,Cat,Cat,Lion,Dog,Cat,Cat,Lion,Lion')
        out=self.output(left)
        def calc():
            try:
                actual=[x.strip() for x in a.get().split(',') if x.strip()]; pred=[x.strip() for x in p.get().split(',') if x.strip()]
                acc,res=classification_metrics(actual,pred); out.delete('1.0','end')
                out.insert('end','STEP 1: Count correct predictions\n')
                out.insert('end',f'Correct = {sum(x==y for x,y in zip(actual,pred))}\nTotal = {len(actual)}\n\n')
                out.insert('end',f'STEP 2: Accuracy = Correct / Total = {acc:.6f} = {acc*100:.2f}%\n\n')
                out.insert('end','STEP 3: Class-wise TP, FP, FN\n')
                for c,(tp,fp,fn,pr,re) in res.items(): out.insert('end',f'{c}: TP={tp}, FP={fp}, FN={fn}\n   Precision={pr:.6f}\n   Recall   ={re:.6f}\n\n')
            except Exception as e: messagebox.showerror('Input error',str(e))
        tk.Button(left,text='Calculate',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',padx=15,pady=8)
        tk.Label(right,text='Formula / Method',bg=CARD,fg=TEXT,font=(FONT,12,'bold')).pack(anchor='w',padx=15,pady=12)
        tk.Label(right,text='Accuracy = Correct / Total\n\nPrecision = TP / (TP + FP)\n\nRecall = TP / (TP + FN)\n\nThe program recomputes all values whenever the data changes.',justify='left',bg=CARD,fg=MUTED,font=(FONT,11)).pack(anchor='nw',padx=15)

    def q2(self):
        body=self.page('Q2 • Linear Regression','Editable X/Y data + prediction. A simple graph is drawn automatically after calculation.')
        top=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); top.pack(fill='x',pady=(0,10))
        entries=[]
        for label,default in [('X values','1,2,3,4,5,6,7,8,9,10'),('Y values','3,5,4,7,8,9,11,10,13,14'),('Predict at X','12')]:
            f=tk.Frame(top,bg=CARD); f.pack(side='left',fill='x',expand=True,padx=10,pady=12)
            tk.Label(f,text=label,bg=CARD,fg=MUTED,font=(FONT,9,'bold')).pack(anchor='w')
            e=tk.Entry(f); e.pack(fill='x'); e.insert(0,default); entries.append(e)
        middle=tk.Frame(body,bg=BG); middle.pack(fill='both',expand=True)
        left=tk.Frame(middle,bg=CARD,highlightbackground=BORDER,highlightthickness=1); left.pack(side='left',fill='both',expand=True,padx=(0,10))
        right=tk.Frame(middle,bg=CARD,highlightbackground=BORDER,highlightthickness=1); right.pack(side='right',fill='both',expand=True,padx=(10,0))
        out=self.output(left)
        graph=tk.Canvas(right,bg='white',highlightthickness=0); graph.pack(fill='both',expand=True,padx=10,pady=10)
        def draw(x,y,m,b):
            graph.delete('all'); w=max(graph.winfo_width(),450); h=max(graph.winfo_height(),300); pad=45
            xmin,xmax=min(x),max(x); ymin,ymax=min(y),max(y)
            if xmax==xmin: xmax=xmin+1
            if ymax==ymin: ymax=ymin+1
            def sx(v): return pad+(v-xmin)/(xmax-xmin)*(w-2*pad)
            def sy(v): return h-pad-(v-ymin)/(ymax-ymin)*(h-2*pad)
            graph.create_line(pad,h-pad,w-pad,h-pad,fill='#9aa7b5'); graph.create_line(pad,pad,pad,h-pad,fill='#9aa7b5')
            for a,bb in zip(x,y):
                graph.create_oval(sx(a)-4,sy(bb)-4,sx(a)+4,sy(bb)+4,fill=BLUE,outline='')
            x1,x2=xmin,xmax; graph.create_line(sx(x1),sy(b+m*x1),sx(x2),sy(b+m*x2),fill=RED,width=2)
            graph.create_text(w/2,20,text='Observed Data + Regression Line',fill=TEXT,font=(FONT,11,'bold'))
        def calc():
            try:
                x=[float(v) for v in entries[0].get().split(',')]; y=[float(v) for v in entries[1].get().split(',')]; px=float(entries[2].get())
                m,b,p=linear_regression(x,y,px); out.delete('1.0','end')
                xm,ym=sum(x)/len(x),sum(y)/len(y)
                out.insert('end','STEP 1: Calculate means\n'); out.insert('end',f'X̄ = {xm:.6f}\nȲ = {ym:.6f}\n\n')
                out.insert('end','STEP 2: Calculate slope and intercept\n'); out.insert('end',f'b1 (slope) = {m:.6f}\nb0 (intercept) = {b:.6f}\n\n')
                out.insert('end',f'STEP 3: Regression model\nŶ = {b:.6f} + ({m:.6f})X\n\n')
                out.insert('end',f'STEP 4: For X = {px}\nŶ = {p:.6f}')
                draw(x,y,m,b)
            except Exception as e: messagebox.showerror('Input error',str(e))
        tk.Button(left,text='Calculate & Draw Graph',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',padx=15,pady=8)

    def pca(self):
        body=self.page('Q2.1 • PCA (OR)','The assignment gives PCA as the OR option. Edit the dataset; the page shows covariance, eigenvalues and 2D transformation.')
        txt=tk.Text(body,height=7,bg=CARD,font=('Courier',11),highlightbackground=BORDER,highlightthickness=1); txt.pack(fill='x'); txt.insert('1.0','2,8,4\n4,12,6\n6,16,8\n8,18,9')
        out=self.output(body)
        def calc():
            try:
                data=[[float(v) for v in line.split(',')] for line in txt.get('1.0','end').strip().splitlines()]
                # Lightweight PCA via symmetric 3x3 power iteration is unnecessary here; use numpy if available.
                try:
                    import numpy as np
                except ImportError:
                    raise RuntimeError('PCA needs NumPy. In your activated venv run: python -m pip install numpy')
                X=np.array(data,float); Z=(X-X.mean(axis=0))/X.std(axis=0,ddof=1); cov=np.cov(Z,rowvar=False); vals,vecs=np.linalg.eigh(cov); order=np.argsort(vals)[::-1]; vals=vals[order]; vecs=vecs[:,order]; trans=Z@vecs[:,:2]
                out.delete('1.0','end'); out.insert('end','STEP 1: Normalize data (Z-score)\n'+str(Z.round(5))+'\n\n')
                out.insert('end','STEP 2: Covariance matrix\n'+str(cov.round(5))+'\n\n')
                out.insert('end','STEP 3: Eigenvalues\n'+str(vals.round(5))+'\n\n')
                out.insert('end','STEP 4: Eigenvectors\n'+str(vecs.round(5))+'\n\n')
                out.insert('end','STEP 5: 2D PCA space\n'+str(trans.round(5)))
            except Exception as e: messagebox.showerror('PCA error',str(e))
        tk.Button(body,text='Calculate PCA',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',pady=8)

    def q3(self):
        body=self.page('Q3 • K-Means Clustering','Edit points or registration number. The assignment-specific initial centroids are generated automatically.')
        top=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); top.pack(fill='x',pady=(0,10))
        tk.Label(top,text='Registration No.',bg=CARD,fg=MUTED).pack(side='left',padx=12,pady=12); reg=tk.Entry(top); reg.pack(side='left',fill='x',expand=True,padx=8); reg.insert(0,'23105128004')
        tk.Label(top,text='C1=(2+x, 8-y)   C2=(9-x, 3+y)',bg=CARD,fg=MUTED).pack(side='right',padx=12)
        left=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); left.pack(side='left',fill='both',expand=True,padx=(0,10)); right=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); right.pack(side='right',fill='both',expand=True,padx=(10,0))
        txt=tk.Text(left,height=8,bg='white'); txt.pack(fill='x',padx=12,pady=12); txt.insert('1.0','A,2,3\nB,3,5\nC,4,2\nD,5,4\nE,8,7\nF,9,5\nG,10,8\nH,11,6')
        out=self.output(left)
        def calc():
            try:
                s=reg.get().strip(); x,y=int(s[-2]),int(s[-1]); c1=(2+x,8-y); c2=(9-x,3+y); points={}
                for line in txt.get('1.0','end').strip().splitlines(): n,a,b=line.split(','); points[n.strip()]=(float(a),float(b))
                hist,f1,f2=kmeans(points,c1,c2); out.delete('1.0','end'); out.insert('end',f'Last digits: x={x}, y={y}\nInitial C1={c1}, C2={c2}\n\n')
                for i,(ass,d,oc1,oc2,nc1,nc2) in enumerate(hist,1):
                    out.insert('end',f'ITERATION {i}\nAssignments: {ass}\nNew C1={nc1}\nNew C2={nc2}\n\n')
                out.insert('end',f'FINAL C1={f1}\nFINAL C2={f2}')
            except Exception as e: messagebox.showerror('K-Means error',str(e))
        tk.Button(left,text='Calculate K-Means',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',padx=12,pady=8)
        tk.Label(right,text='Step-wise method',bg=CARD,fg=TEXT,font=(FONT,12,'bold')).pack(anchor='w',padx=15,pady=12)
        tk.Label(right,text='1. Read x and y from the last two registration digits.\n\n2. Build the personalized initial centroids.\n\n3. Calculate distance of every point from C1 and C2.\n\n4. Assign each point to the nearest centroid.\n\n5. Recalculate centroids and repeat until unchanged.',justify='left',bg=CARD,fg=MUTED,font=(FONT,11)).pack(anchor='nw',padx=15)

    def loan_rows(self):
        return [['Young','Low','Poor','No'],['Young','High','Good','No'],['Middle','High','Good','Yes'],['Middle','Low','Good','Yes'],['Middle','High','Poor','Yes'],['Old','Low','Poor','No'],['Old','High','Good','Yes'],['Old','High','Poor','Yes'],['Young','Low','Good','No'],['Middle','Low','Poor','Yes']]

    def q4(self):
        body=self.page('Q4 • Information Gain','Edit the loan dataset. The root is the attribute with the largest information gain.')
        txt=tk.Text(body,height=12,bg=CARD,font=('Courier',10),highlightbackground=BORDER,highlightthickness=1); txt.pack(fill='x')
        for r in self.loan_rows(): txt.insert('end',','.join(r)+'\n')
        out=self.output(body)
        def calc():
            try:
                rows=[line.split(',') for line in txt.get('1.0','end').strip().splitlines()]; base=entropy([r[-1] for r in rows]); out.delete('1.0','end'); out.insert('end',f'STEP 1: Entropy(S) = {base:.6f}\n\n')
                gains={}
                for i,name in enumerate(['Age','Income','Credit Score']):
                    g,b,groups=info_gain(rows,i); gains[name]=g; out.insert('end',f'STEP 2: {name}\n')
                    for value,labels in groups.items(): out.insert('end',f'  {value}: count={len(labels)}, entropy={entropy(labels):.6f}\n')
                    out.insert('end',f'  Gain({name}) = {g:.6f}\n\n')
                out.insert('end',f'STEP 3: Root Node = {max(gains,key=gains.get)}')
            except Exception as e: messagebox.showerror('Input error',str(e))
        tk.Button(body,text='Calculate Information Gain',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',pady=8)

    def q41(self):
        body=self.page('Q4.1 • Naive Bayes','Edit the dataset and the new customer. The classifier recomputes the posterior score for Yes/No.')
        txt=tk.Text(body,height=11,bg=CARD,font=('Courier',10),highlightbackground=BORDER,highlightthickness=1); txt.pack(fill='x')
        for r in self.loan_rows(): txt.insert('end',','.join(r)+'\n')
        f=tk.Frame(body,bg=BG); f.pack(fill='x',pady=8); tk.Label(f,text='New customer (Age, Income, Credit):',bg=BG,fg=MUTED).pack(side='left'); new=tk.Entry(f); new.pack(side='left',fill='x',expand=True,padx=10); new.insert(0,'Middle,High,Good')
        out=self.output(body)
        def calc():
            try:
                rows=[line.split(',') for line in txt.get('1.0','end').strip().splitlines()]; features=[v.strip() for v in new.get().split(',')]; classes=['Yes','No']; out.delete('1.0','end'); scores={}
                for cls in classes:
                    sub=[r for r in rows if r[-1]==cls]; score=len(sub)/len(rows); out.insert('end',f'Class {cls}: P({cls})={len(sub)/len(rows):.4f}\n')
                    for i,v in enumerate(features):
                        prob=sum(r[i]==v for r in sub)/len(sub); score*=prob; out.insert('end',f'  P(feature {i+1}={v}|{cls})={prob:.4f}\n')
                    scores[cls]=score; out.insert('end',f'  Unnormalized posterior={score:.8f}\n\n')
                out.insert('end',f'Prediction = {max(scores,key=scores.get)}')
            except Exception as e: messagebox.showerror('Naive Bayes error',str(e))
        tk.Button(body,text='Calculate Naive Bayes',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',pady=8)

    def q5(self):
        body=self.page('Q5 • Bayesian Network','Edit the CPT values for the exact event requested in the assignment.')
        fields=[('P(Creative=T)','0.69932'),('P(Smart=T)','0.70472'),('P(Party=T)','0.60216'),('P(Project=T | C=T,S=T)','0.90484'),('P(Mac=T | C=T,S=T)','0.65864'),('P(HW=T | S=T,Party=F)','0.89790'),('P(Success=T | Project=T,HW=T)','0.89633'),('P(Happy=T | Success=T,Mac=F,Party=F)','0.30769')]
        entries={}
        box=tk.Frame(body,bg=CARD,highlightbackground=BORDER,highlightthickness=1); box.pack(fill='x',pady=(0,10))
        for label,val in fields:
            r=tk.Frame(box,bg=CARD); r.pack(fill='x',padx=12,pady=4); tk.Label(r,text=label,width=42,anchor='w',bg=CARD,fg=MUTED).pack(side='left'); e=tk.Entry(r); e.pack(side='left',fill='x',expand=True); e.insert(0,val); entries[label]=e
        out=self.output(body)
        def calc():
            try:
                v={k:float(e.get()) for k,e in entries.items()}; party_f=1-v['P(Party=T)']; mac_f=1-v['P(Mac=T | C=T,S=T)']; happy_f=1-v['P(Happy=T | Success=T,Mac=F,Party=F)']
                factors=[v['P(Creative=T)'],v['P(Smart=T)'],party_f,v['P(Project=T | C=T,S=T)'],mac_f,v['P(HW=T | S=T,Party=F)'],v['P(Success=T | Project=T,HW=T)'],happy_f]
                result=math.prod(factors); out.delete('1.0','end'); out.insert('end','STEP 1: Convert complements\n'); out.insert('end',f'P(Party=F)={party_f:.6f}\nP(Mac=F)={mac_f:.6f}\nP(Happy=F)={happy_f:.6f}\n\n'); out.insert('end','STEP 2: Multiply Bayesian Network factors\n'); out.insert('end',' × '.join(f'{x:.6f}' for x in factors)+f'\n\nSTEP 3: Final probability = {result:.10f}\nPercentage = {result*100:.6f}%')
            except Exception as e: messagebox.showerror('Bayesian Network error',str(e))
        tk.Button(body,text='Calculate Probability',command=calc,bg=BLUE,fg='black',bd=0,font=(FONT,10,'bold'),padx=18,pady=8).pack(anchor='e',pady=8)

if __name__ == '__main__':
    App().mainloop()
