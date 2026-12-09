(() => {
  const skipped = "button,[role=button],svg,script,style,[hidden],[aria-hidden=true],.sr-only";
  const tick = String.fromCharCode(96);

  function linkTarget(el) {
    try {
      const url = new URL(el.getAttribute("href"), el.baseURI);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password
          || url.hostname === "hovernotes.io" && url.pathname.startsWith("/extension/")) return null;
      for (const key of Array.from(url.searchParams.keys())) {
        if (/token|auth|session|secret|password|credential|api[-_]?key|signature/i.test(key)) url.searchParams.delete(key);
      }
      return url.href.replaceAll("(", "%28").replaceAll(")", "%29");
    } catch {
      return null;
    }
  }

  function render(node, markdown, depth = 0) {
    if (node.nodeType === Node.TEXT_NODE) return node.nodeValue;
    if (node.nodeType !== Node.ELEMENT_NODE || node.matches(skipped)) return "";
    const math = node.matches(".katex-display,.katex,math");
    if (math) {
      const tex = node.querySelector('annotation[encoding="application/x-tex"]')?.textContent;
      const expression = tex || node.querySelector("math")?.getAttribute("alttext")
        || node.getAttribute("alttext") || node.querySelector("semantics > :first-child")?.textContent
        || node.querySelector(".katex-html")?.textContent || node.textContent;
      return node.matches(".katex-display") ? "\n\n\\[" + expression + "\\]\n\n" : "\\(" + expression + "\\)";
    }
    const child = entry => render(entry, markdown, depth);
    if (node.matches("br")) return "\n";
    if (node.matches("hr")) return markdown ? "\n\n---\n\n" : "\n\n";
    if (node.matches("img")) return node.getAttribute("alt") || "";
    if (node.matches("table")) {
      const rows = Array.from(node.rows, row => Array.from(row.cells, cell =>
        child(cell).trim().replace(/\r?\n/g, markdown ? "<br>" : " ")));
      if (!rows.length) return "";
      if (!markdown) return "\n\n" + rows.map(row => row.join("\t")).join("\n") + "\n\n";
      const width = Math.max(...rows.map(row => row.length));
      const line = row => "| " + [...row, ...Array(width - row.length).fill("")]
        .map(value => value.replaceAll("|", "\\|")).join(" | ") + " |";
      return "\n\n" + [line(rows[0]), line(Array(width).fill("---")), ...rows.slice(1).map(line)].join("\n") + "\n\n";
    }
    if (node.matches("pre")) {
      const code = node.querySelector("code");
      const source = (code || node).textContent.replace(/\n$/, "");
      const lang = Array.from(code?.classList || []).find(c => /^language-[\w+-]+$/.test(c))?.slice(9) || "";
      const max = Math.max(2, ...Array.from(source.matchAll(new RegExp(tick + "+", "g")), m => m[0].length));
      return "\n\n" + (markdown ? tick.repeat(max + 1) + lang + "\n" + source + "\n" + tick.repeat(max + 1) : source) + "\n\n";
    }
    if (node.matches("ol,ul")) {
      const rows = Array.from(node.children).filter(el => el.matches("li"));
      return "\n" + rows.map((li, i) => {
        const prefix = node.matches("ol") ? ((node.start || 1) + i) + ". " : "- ";
        const inline = Array.from(li.childNodes).filter(n => !n.matches?.("ol,ul")).map(child).join("").trim();
        const nested = Array.from(li.children).filter(n => n.matches("ol,ul"))
          .map(n => render(n, markdown, depth + 1).trimEnd()).join("");
        return "  ".repeat(depth) + prefix + inline + nested;
      }).join("\n") + "\n";
    }
    const inner = Array.from(node.childNodes, child).join("");
    if (node.matches("a")) {
      const target = markdown && linkTarget(node);
      return target && inner ? "[" + inner.replaceAll("]", "\\]") + "](" + target + ")" : inner;
    }
    if (markdown && inner.trim() && node.matches("strong,b")) return "**" + inner + "**";
    if (markdown && inner.trim() && node.matches("em,i")) return "*" + inner + "*";
    if (markdown && inner.trim() && node.matches("s,del")) return "~~" + inner + "~~";
    if (markdown && inner.trim() && node.matches("code")) {
      const max = Math.max(0, ...Array.from(inner.matchAll(new RegExp(tick + "+", "g")), m => m[0].length));
      const fence = tick.repeat(max + 1);
      const pad = inner.startsWith(tick) || inner.endsWith(tick) ? " " : "";
      return fence + pad + inner + pad + fence;
    }
    if (/^h[1-6]$/.test(node.localName)) return "\n\n" + (markdown ? "#".repeat(Number(node.localName[1])) + " " : "") + inner.trim() + "\n\n";
    if (node.matches("blockquote")) return "\n\n" + (markdown ? inner.trim().split("\n").map(line => "> " + line).join("\n") : inner.trim()) + "\n\n";
    return node.matches("p,section") ? "\n\n" + inner + "\n\n" : inner;
  }

  function convert(body, markdown) {
    const raw = Array.from(body.childNodes, node => render(node, markdown)).join("");
    // Keep code and table whitespace, while removing the extra boundaries between adjacent blocks.
    return raw.replace(/^\n+|\n+$/g, "").trim();
  }

  function hasAnswer(bodies) {
    return bodies.some(body => {
      if (!body.checkVisibility()) return false;
      if (body.querySelector(".katex,math")) return true;
      const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
      for (let n = walker.nextNode(); n; n = walker.nextNode()) {
        if (n.nodeValue.trim() && !n.parentElement.closest(skipped)
            && n.parentElement.checkVisibility({ checkVisibilityCSS: true })) return true;
      }
      return false;
    });
  }

  globalThis.hovieAnswer = {
    hasAnswer,
    extract: bodies => ({
      answer: bodies.map(body => convert(body, false)).filter(Boolean).join("\n\n"),
      answer_markdown: bodies.map(body => convert(body, true)).filter(Boolean).join("\n\n"),
    }),
  };
})();
