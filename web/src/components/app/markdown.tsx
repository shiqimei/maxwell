// Markdown for model text, task prompts and fetched pages: GFM, single newlines kept as line breaks
// (model output is rarely written as strict Markdown), and $…$ / $$…$$ math via KaTeX.
// Raw HTML is shown as text, never rendered. Loaded lazily so the parser and KaTeX stay out of the main bundle.
import "katex/dist/katex.min.css";

import { isValidElement, type ReactElement, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

import { cn } from "@/lib/cn";

type MdNode = { type: string; value?: string; children?: MdNode[] };
/** Raw HTML in model text (e.g. `<file>` placeholders) is shown literally rather than rendered or dropped. */
function remarkHtmlAsText() {
  const walk = (n: MdNode) => {
    if (n.type === "html") n.type = "text";
    n.children?.forEach(walk);
  };
  return (tree: MdNode) => walk(tree);
}

const remarkPlugins = [remarkGfm, remarkBreaks, remarkMath, remarkHtmlAsText];
const rehypePlugins: NonNullable<Parameters<typeof ReactMarkdown>[0]["rehypePlugins"]> = [[rehypeKatex, { throwOnError: false, strict: false }]];

const safeHref = (href?: string) => (href && /^(https?:|mailto:|#)/i.test(href) ? href : undefined);

function textOf(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (isValidElement(node)) return textOf((node as ReactElement<{ children?: ReactNode }>).props.children);
  return "";
}

/**
 * Pandoc's rule for inline `$…$`: math only if the opening `$` is followed by a non-space, the closing `$` is
 * preceded by a non-space and not followed by a digit. Other dollar signs (prices, shell vars) are escaped.
 * Fenced blocks and inline code are left untouched.
 */
function escapeStrayDollars(md: string): string {
  return md
    .split(/(```[\s\S]*?(?:```|$))/g)
    .map((chunk, i) =>
      i % 2
        ? chunk
        : chunk
            .split(/(`[^`\n]*`)/g)
            .map((seg, j) => (j % 2 ? seg : escapeSegment(seg)))
            .join(""),
    )
    .join("");
}

function escapeSegment(seg: string): string {
  let out = "";
  let i = 0;
  while (i < seg.length) {
    const c = seg[i];
    if (c === "\\") {
      out += seg.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (c !== "$") {
      out += c;
      i++;
      continue;
    }
    if (seg[i + 1] === "$") {
      // Display math: keep `$$…$$` as is.
      const end = seg.indexOf("$$", i + 2);
      if (end > 0) {
        out += seg.slice(i, end + 2);
        i = end + 2;
        continue;
      }
      out += "\\$\\$";
      i += 2;
      continue;
    }
    let close = -1;
    for (let k = i + 1; k < seg.length && seg[k] !== "\n"; k++) {
      if (seg[k] === "\\") {
        k++;
        continue;
      }
      if (seg[k] === "$") {
        close = k;
        break;
      }
    }
    const inner = close > 0 ? seg.slice(i + 1, close) : "";
    if (close > 0 && inner && !/^\s/.test(inner) && !/\s$/.test(inner) && !/\d/.test(seg[close + 1] ?? "")) {
      out += seg.slice(i, close + 1);
      i = close + 1;
    } else {
      out += "\\$";
      i++;
    }
  }
  return out;
}

export type MarkdownProps = {
  text: string;
  className?: string;
  /** Renders fenced code blocks; defaults to a plain <pre>. */
  block?: (code: string, lang: string | undefined) => ReactNode;
};

export default function Markdown({ text, className, block }: MarkdownProps) {
  const components: Components = {
    p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,
    h1: ({ children }) => <h3 className="mb-1.5 mt-3 text-[14px] font-semibold first:mt-0">{children}</h3>,
    h2: ({ children }) => <h3 className="mb-1.5 mt-3 text-[14px] font-semibold first:mt-0">{children}</h3>,
    h3: ({ children }) => <h4 className="mb-1 mt-3 text-[13px] font-semibold first:mt-0">{children}</h4>,
    h4: ({ children }) => <h4 className="mb-1 mt-2.5 text-[13px] font-medium first:mt-0">{children}</h4>,
    h5: ({ children }) => <h5 className="mb-1 mt-2 font-medium first:mt-0">{children}</h5>,
    h6: ({ children }) => <h6 className="mb-1 mt-2 font-medium first:mt-0">{children}</h6>,
    ul: ({ children }) => <ul className="my-2 list-disc space-y-0.5 pl-5 first:mt-0 last:mb-0">{children}</ul>,
    ol: ({ children, start }) => <ol start={start} className="my-2 list-decimal space-y-0.5 pl-5 first:mt-0 last:mb-0">{children}</ol>,
    li: ({ children }) => <li className="pl-0.5 marker:text-muted-foreground">{children}</li>,
    blockquote: ({ children }) => <blockquote className="my-2 border-l-2 border-border pl-3 text-muted-foreground">{children}</blockquote>,
    hr: () => <hr className="my-3 border-border" />,
    a: ({ href, children }) => (
      <a href={safeHref(href)} target="_blank" rel="noopener noreferrer" className="underline decoration-border underline-offset-2 hover:decoration-foreground">
        {children}
      </a>
    ),
    table: ({ children }) => (
      <div className="my-2 overflow-x-auto">
        <table className="w-auto border-collapse text-[12px]">{children}</table>
      </div>
    ),
    th: ({ children }) => <th className="border border-border bg-muted/60 px-2 py-1 text-left font-medium">{children}</th>,
    td: ({ children }) => <td className="border border-border px-2 py-1 align-top">{children}</td>,
    img: ({ alt }) => <span className="text-muted-foreground">[{alt || "image"}]</span>,
    code: ({ children }) => <code className="rounded bg-muted px-1 py-0.5 font-mono text-[0.92em]">{children}</code>,
    pre: ({ children }) => {
      const el = children as ReactElement<{ className?: string; children?: ReactNode }>;
      const code = textOf(el?.props?.children).replace(/\n$/, "");
      const lang = /language-([\w+-]+)/.exec(el?.props?.className ?? "")?.[1];
      return block ? (
        <div className="my-2 first:mt-0 last:mb-0">{block(code, lang)}</div>
      ) : (
        <pre className="my-2 overflow-x-auto whitespace-pre-wrap rounded-md bg-muted px-3 py-2.5 font-mono text-[11.5px] leading-[1.6]">{code}</pre>
      );
    },
  };

  return (
    <div className={cn("break-words [&_.katex-display]:my-2 [&_.katex-display]:overflow-x-auto [&_.katex-display]:overflow-y-hidden [&_.katex-display]:py-1", className)}>
      <ReactMarkdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins} components={components}>
        {escapeStrayDollars(text)}
      </ReactMarkdown>
    </div>
  );
}
