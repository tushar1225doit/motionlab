import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pipeline import ROOT, LABELS, CHECKPOINT, Predictor, read_window, CONDITIONS

st.set_page_config("MotionLab • HAR", layout="wide")
st.markdown("""<style>
.block-container{max-width:1320px;padding-top:3.6rem;padding-bottom:2rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{max-width:260px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
h1{font-size:clamp(1.7rem,3vw,2.25rem)!important;padding:0 0 .4rem!important}
h1,h2,h3{letter-spacing:-.03em}
.eyebrow{letter-spacing:2px;color:#007865;font-size:12px;font-weight:700}
.card{background:white;padding:14px 18px;border-radius:14px;border:1px solid #dfe7ed}
.card b{font-size:32px;display:block;letter-spacing:-1px}
.champion{background:#dbf8ed;border-color:#96e3ca;color:#005947}
.signal-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;
gap:6px 12px;padding:13px 15px 26px;background:white;color:#193347;font-size:15px;font-weight:650;
border-radius:13px 13px 0 0}
.axes{display:flex;gap:12px;font-size:12px;align-items:center}
.axes span{display:inline-flex;align-items:center;gap:4px}
.axes i{width:14px;height:3px;border-radius:4px}
[data-testid="stPlotlyChart"]{border-radius:0 0 13px 13px;overflow:hidden}
</style>""",unsafe_allow_html=True)

import base64
from math import sin, cos, pi, hypot, sqrt


@st.cache_data(show_spinner=False)
def activity_art(label, animate):
    """Illustrative side-view skeleton. Never used as a model input."""
    active = label in LABELS[:3]
    rise = {"Upstairs": -16, "Downstairs": 16}.get(label, 0)
    stride = 34 if rise else 43
    n = (28 if active else 12) if animate else 1
    duration = 1.48 if rise else 1.12 if active else 4
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 260">
    <defs>
      <radialGradient id="o"><stop stop-color="#155467"/><stop offset="1" stop-color="#0b1c34"/></radialGradient>
      <linearGradient id="m"><stop stop-color="#117989"/><stop offset="1" stop-color="#3bdfbe"/></linearGradient>
    </defs>
    <ellipse cx="250" cy="147" rx="202" ry="155" fill="url(#o)"/>
    <g stroke="#2ea39f" stroke-opacity=".28" stroke-width=".8">''']
    for i in range(-9,10):
        svg.append(f'<path d="M{246+i*17} 196 L{246+i*54} 270"/>')
    for y in [196,201,208,218,232,252]:
        svg.append(f'<path d="M0 {y}H400"/>')
    svg.append('</g>')
    if rise:
        path = ' '.join(f'h{stride} v{rise}' for _ in range(10))
        svg.append(f'<path d="M{245-4.5*stride} {220-4*rise} {path}" fill="none" stroke="#62d5c9" stroke-width="2">')
        if animate:
            svg.append(f'<animateTransform attributeName="transform" type="translate" from="0 0" to="{-2*stride} {-2*rise}" dur="{duration}s" repeatCount="indefinite"/>')
        svg.append('</path>')
    if label == "Sitting":
        svg.append('<path d="M195 109 V166 H250 M199 166V222 M244 166V222" stroke="#68bdb6" stroke-width="5" fill="none"/>')
    if label == "Lying":
        svg.append('<path d="M89 175H357 M100 175V208 M346 175V208" stroke="#68bdb6" stroke-width="5" fill="none"/>')

    def frame(t):
        # Each link is a tapered polygon with an internal triangular mesh.
        parts = []
        def link(a,b,w,v):
            x,y = a
            dx,dy = b[0]-x,b[1]-y
            length = max(hypot(dx,dy),.01)
            def point(u,r):
                return f"{x+u*dx-r*dy/length:.1f},{y+u*dy+r*dx/length:.1f}"
            left, right = [], []
            for u,r in [(0,w*.7),(.26,w),(.63,(w+v)*.46),(1,v)]:
                left.append(point(u,r))
                right.append(point(u,-r))
            outline = 'M'+' '.join(left+right[::-1])+'Z'
            mesh = ' '.join('M'+left[j]+' '+right[j]+' '+left[j+1] for j in range(3))
            parts.append((outline,mesh))
        wave = sin(2*pi*t)
        hip = (245, 120 + 2.8*cos(4*pi*t)) if active else (245,117)
        if rise:
            hip = (245, 129 + 2*cos(4*pi*t))
        if label == "Sitting":
            hip=(211,155)
        shoulder=(hip[0]+(10 if active else 2), hip[1]-53-wave*1.3)
        if label=="Lying":
            hip=(232,161)
            shoulder=(178,160-wave)
        def limb(side):
            phase=(t+side*.5)%1
            q=min(1,phase*2)
            swing=max(0,phase*2-1)
            smooth=swing*swing*(3-2*swing)
            x=245+stride*(.5-2*phase+2*smooth)
            y=214+rise*(.5-2*phase+2*smooth)- (27 if rise else 16)*sin(pi*swing)
            ankle=(x,y)
            if not active:
                ankle=(hip[0]+side*10-5,214)
            if label=="Sitting":
                ankle=(267+side*7,214)
            if label=="Lying":
                ankle=(329,163+side*3)
            dx,dy=ankle[0]-hip[0],ankle[1]-hip[1]
            d=hypot(dx,dy)
            h=sqrt(max(0,49**2-(d/2)**2))
            knee=(hip[0]+dx/2+dy*h/d,hip[1]+dy/2-dx*h/d)
            toe=(ankle[0]+15,ankle[1]+4)
            if label=="Lying":
                toe=(ankle[0]+4,ankle[1]-15)
            sx,sy=shoulder
            angle=-.49*cos(2*pi*phase) if active else -.10
            elbow=(sx+31*sin(angle),sy+31*cos(angle))
            hand=(elbow[0]+30*sin(angle+(.63 if active else .21)),elbow[1]+30*cos(angle+(.63 if active else .21)))
            if label=="Sitting":
                elbow,hand=(218,135),(249,145)
            if label=="Lying":
                elbow,hand=(209,164),(241,159)
            link(hip,knee,11,6)
            link(knee,ankle,7.6,3.8)
            link(ankle,toe,4,2.4)
            return shoulder,elbow,hand
        def arm(joints):
            a,b,c=joints
            link(a,b,7.8,4.7)
            link(b,c,5.9,3.7)
        arm(limb(0))
        sx,sy=shoulder
        head=(sx+5,sy-24) if label!="Lying" else (sx-25,sy-1)
        link(hip,shoulder,13,16)
        link(shoulder,head,6,6)
        hx,hy=head
        link((hx,hy-12),(hx+1,hy+12),11,7)
        arm(limb(1))
        return parts
    frames=[frame(i/n) for i in range(n)]
    for j in range(len(frames[0])):
        for kind in (0,1):
            values=[f[j][kind] for f in frames]
            fill = 'none' if kind else 'url(#m)'
            opacity = .52 if j<5 else .95
            svg.append(f'<path d="{values[0]}" fill="{fill}" opacity="{opacity}" stroke="#9affeb" stroke-width="{.45 if kind else .9}">')
            if animate:
                paths=';'.join(values+[values[0]])
                svg.append(f'<animate attributeName="d" values="{paths}" dur="{duration}s" repeatCount="indefinite"/>')
            svg.append('</path>')
    svg.append('</svg>')
    return base64.b64encode(''.join(svg).encode()).decode()


def pose_card(label):
    animated = st.session_state.get("motion", True)
    data = activity_art(label,animated)
    st.markdown(f"""<div style="background:#0b1c34;border-radius:14px;height:268px;position:relative;overflow:hidden">
    <img alt="{label} illustration" style="width:100%;height:100%;object-fit:contain" src="data:image/svg+xml;base64,{data}">
    <div style="position:absolute;top:15px;left:16px;color:#75ebd0;font-size:12px;letter-spacing:1px">SAMPLE ACTIVITY
    <div style="color:white;font-size:23px;font-weight:650;letter-spacing:0">{label}</div></div></div>""",unsafe_allow_html=True)


NAMES = ["MLP", "Standard CNN", "Robust CNN"]
SCENARIOS = ["Both sensors", "Missing accelerometer", "Missing gyroscope"]
scores = pd.read_csv(ROOT/"benchmark.csv").pivot(index="condition",columns="model",values="macro_f1")
scores = scores.loc[CONDITIONS,NAMES]
scores.index = SCENARIOS
pages = ["Overview", "Sensor explorer", "Activity prediction", "Robustness simulator"]
with st.sidebar:
    st.markdown("## :material/ecg_heart: MotionLab")
    st.caption("HUMAN ACTIVITY RECOGNITION")
    page = st.radio("Navigation",pages,index=3,label_visibility="collapsed")
    st.divider()
    st.caption("UCI HAR  /  TEST DATA")
    sample = st.selectbox("Example activity",LABELS)
    file = st.file_uploader("Or upload one raw window", type="csv")
    path = ROOT / "samples" / (sample + ".csv")
    st.download_button("Download sample CSV",path.read_bytes(),path.name)
    st.caption("Tushar Galhotra  ·  Applied Data Science")

st.markdown('<div class="eyebrow">MOTIONLAB &nbsp; / &nbsp; UCI HAR</div>',unsafe_allow_html=True)
st.title(page)
if page == pages[0]:
    st.write("How well can a phone recognise six activities when a sensor fails?")
    st.subheader("Macro F1 across 2,947 test windows")
    st.dataframe(scores.style.format("{:.4f}"))
    st.bar_chart(scores, stack=False, color=["#8392a8","#3557a4","#008370"])
    st.write("The robust CNN reduced the average Macro F1 drop by 60.1% compared with the standard CNN. Both simulated failures received equal weight.")
    st.caption("Single training run per selected model. The simulator masks standardised channels with zeros.")
    st.subheader("Experiment results")
    report = ROOT / "reports"
    tabs = st.tabs(["Validation search", "Test metrics", "Confusion matrices"])
    with tabs[0]:
        searches = {"CNN depth":"cnn_depth","CNN filters":"cnn_filters","CNN kernel size":"cnn_kernels",
                    "MLP depth":"mlp_depth","MLP width":"mlp_width"}
        choice = st.selectbox("Search stage",list(searches))
        st.dataframe(pd.read_csv(report/(searches[choice]+".csv")),hide_index=True)
        st.caption("Original Colab run • Each stage selects the highest validation Macro F1.")
    with tabs[1]:
        st.dataframe(pd.read_csv(report/"evaluation.csv").round(4),hide_index=True)
        st.dataframe(pd.read_csv(report/"degradation.csv").round(4),hide_index=True)
    with tabs[2]:
        st.image(str(report/"confusion_matrices.svg"))
        st.caption("Rows show observed activities. Columns show predicted activities. Each row sums to 100% before rounding.")
    st.stop()

try:
    raw = read_window(file if file is not None else path)
except (ValueError, UnicodeError) as error:
    st.error(str(error))
    st.stop()

a,b,c = st.columns([1.2,1,1])
a.markdown("**Sensor availability**")
acc = b.toggle("Accelerometer",True)
gyro = c.toggle("Gyroscope",False)
if file is None and page in (pages[2],pages[3]):
    st.sidebar.toggle("Animate illustration",True,key="motion")
if not (acc or gyro):
    st.warning("Enable at least one sensor to continue.")
    st.stop()
idx = 0 if acc and gyro else (1 if gyro else 2)
st.caption(("Example label • " + sample if file is None else "Uploaded window • Unknown activity") +
           "   /   128 readings at 50 Hz   /   2.56 seconds")

def trace(start, title):
    colours = ["#008975", "#7857d0", "#ce700b"]
    legend = "".join(
        f'<span><i style="background:{colour}"></i>{axis}</span>'
        for axis, colour in zip("XYZ", colours)
    )
    # Keep the header outside the plot so it can wrap in a narrow column.
    with st.container(gap=None):
        st.markdown(
            f'<div class="signal-head">{title}<div class="axes">{legend}</div></div>',
            unsafe_allow_html=True,
        )
        fig = go.Figure()
        for i, colour in enumerate(colours):
            fig.add_scatter(x=[j / 50 for j in range(len(raw))],
                            y=raw[:, start+i].tolist(), name="XYZ"[i],
                            mode="lines", line=dict(color=colour, width=2))
        fig.update_layout(
            height=222, showlegend=False, margin=dict(l=52, t=12, b=55, r=22),
            font=dict(size=12, color="#39526a"), hovermode="x unified",
            paper_bgcolor="white", plot_bgcolor="white",
        )
        fig.update_xaxes(title_text="Time (s)", title_standoff=8, automargin=True,
                         nticks=6, gridcolor="#edf1f5", zeroline=False)
        fig.update_yaxes(automargin=True, nticks=5, gridcolor="#e8eef4",
                         zerolinecolor="#acbdca")
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False})

if file is None and page in (pages[2],pages[3]):
    illustration, signals = st.columns([1,1.22])
    with illustration:
        pose_card(sample)
    with signals:
        if acc and gyro:
            left, right = st.tabs(["Accelerometer", "Gyroscope"])
            with left:
                trace(0,"Total acceleration (g)")
            with right:
                trace(3,"Angular velocity (rad/s)")
        elif acc:
            trace(0,"Total acceleration (g)")
        else:
            trace(3,"Angular velocity (rad/s)")
    st.caption("The illustration shows the example label. It is independent of the model predictions and sensor timing.")
elif page != pages[2]:
    charts = st.columns(2 if acc and gyro else 1)
    if acc:
        with charts[0]:
            trace(0,"Total acceleration (g)")
    if gyro:
        with charts[-1]:
            trace(3,"Angular velocity (rad/s)")
if page == pages[3]:
    st.subheader("Model comparison")
    st.caption("Macro F1 across 2,947 test windows  •  " + SCENARIOS[idx] +
               "  •  Independent of the selected sample")
    row = scores.iloc[idx]
    for col,name in zip(st.columns(3),NAMES):
        delta = row[name] - scores.iloc[0][name]
        style = "champion" if row[name] == row.max() else ""
        col.markdown(f'<div class="card {style}">{name}<b>{row[name]:.4f}</b>{delta:+.4f} vs both sensors</div>',unsafe_allow_html=True)
if page == pages[1]:
    st.dataframe(pd.DataFrame(raw,columns=["Acc X","Acc Y","Acc Z","Gyro X","Gyro Y","Gyro Z"]).iloc[:,0 if acc else 3:6 if gyro else 3])
    st.stop()
st.subheader("Predictions for this window")
if not CHECKPOINT.exists():
    st.info("To predict this window, copy your trusted har_models.pt into models/ and refresh.")
else:
    @st.cache_resource
    def load_model(modified):
        return Predictor()
    try:
        result = load_model(CHECKPOINT.stat().st_mtime_ns).predict(raw,CONDITIONS[idx])
        for col, item in zip(st.columns(3), result):
            col.markdown(
                f'<div class="card">{item["model"]}<b style="font-size:22px">{item["activity"]}</b>'
                f'{item["score"]:.2%} softmax score</div>', unsafe_allow_html=True
            )
        st.caption("Score is the highest softmax output. It has not been calibrated.")
    except Exception as error:
        st.error(f"Could not run your checkpoint. {error}")
