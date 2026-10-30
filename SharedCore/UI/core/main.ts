import { mount } from "svelte";
import App from "../components/App.svelte";

export { App };

const target = typeof document !== "undefined" ? document.getElementById("app") : null;
const app = target ? mount(App, { target }) : null;

export default app;
