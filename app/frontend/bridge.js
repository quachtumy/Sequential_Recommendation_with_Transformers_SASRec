// Project: CineNext AI — Team 39
// Responsible Student: Both students | Purpose: Relay Streamlit state and UI actions
const screen = document.getElementById("screen");
let payload, page = -1;
function streamlit(type, data = {}) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...data}, "*");
}
function deliver() {
  screen.contentWindow.postMessage({type: "cinenext:state", payload}, "*");
}
window.addEventListener("message", event => {
  if (event.source === window.parent && event.data.type === "streamlit:render") {
    payload = event.data.args.payload;
    if (page !== payload.state.page) {
      page = payload.state.page;
      const base = new URL("./", location.href).href;
      const doc = new DOMParser().parseFromString(event.data.args.source, "text/html");
      const css = doc.createElement("link");
      css.rel = "stylesheet"; css.href = base + "live.css"; doc.head.append(css);
      const script = doc.createElement("script");
      script.src = base + "screen.js"; doc.body.append(script);
      screen.srcdoc = "<!doctype html>" + doc.documentElement.outerHTML;
    } else deliver();
  }
  if (event.source !== screen.contentWindow) return;
  if (event.data.type === "cinenext:ready") deliver();
  if (event.data.type === "cinenext:height") {
    const height = Math.max(760, Math.min(30000, event.data.height));
    screen.style.height = height + "px";
    streamlit("streamlit:setFrameHeight", {height});
  }
  if (event.data.type === "cinenext:event") {
    streamlit("streamlit:setComponentValue", {value: event.data.value, dataType: "json"});
  }
});
streamlit("streamlit:componentReady", {apiVersion: 1});
streamlit("streamlit:setFrameHeight", {height: 900});
