import { HELP_SECTIONS } from "./helpContent.js";

export function mountHelpCard() {
	const btn = document.getElementById("helpButton");
	const card = document.getElementById("helpCard");
	if (!btn || !card) return;

	card.innerHTML = renderHelp();

	let showTimeout = null;
	let hideTimeout = null;

	const show = () => {
		clearTimeout(hideTimeout);
		showTimeout = setTimeout(() => {
			card.classList.add("helpCard--open");
		}, 60);
	};

	const hide = () => {
		clearTimeout(showTimeout);
		hideTimeout = setTimeout(() => {
			card.classList.remove("helpCard--open");
		}, 90);
	};

	btn.addEventListener("mouseenter", show);
	btn.addEventListener("mouseleave", hide);
	card.addEventListener("mouseenter", show);
	card.addEventListener("mouseleave", hide);

	btn.addEventListener("focus", show);
	btn.addEventListener("blur", hide);
}

function renderHelp() {
	return `
		<div class="helpCard__title">How this app works</div>
		<div class="helpCard__body">
			${HELP_SECTIONS.map((s) => sectionHTML(s)).join("")}
		</div>
	`;
}

function sectionHTML(s) {
	return `
		<div class="helpCard__section">
			<div class="helpCard__h">${escapeHTML(s.title)}</div>
			<ul class="helpCard__list">
				${s.body.map((t) => `<li>${escapeHTML(t)}</li>`).join("")}
			</ul>
		</div>
	`;
}

function escapeHTML(str) {
	return String(str)
		.replaceAll("&", "&amp;")
		.replaceAll("<", "&lt;")
		.replaceAll(">", "&gt;")
		.replaceAll('"', "&quot;")
		.replaceAll("'", "&#039;");
}
