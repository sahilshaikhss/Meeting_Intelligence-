import { Fragment, useState } from "react";

type Part = { kind: "text" | "code"; content: string; language?: string };

const keywords = new Set((
  "const let var function return if else for while switch case break continue class extends " +
  "import export from as default async await try catch finally throw new this true false null undefined " +
  "def lambda pass in not and or print with self None True False class public private static void " +
  "int string boolean interface type enum package select where from join create table insert update delete " +
  "async await yield elif raise import except finally True False None"
).split(/\s+/));

const codeTokens = /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|<\/?[A-Za-z][^>]*>|\b\d+(?:\.\d+)?\b|\b[A-Za-z_$][\w$]*\b|=>|[{}()[\].,:;])/g;

function colorCode(code: string) {
  return code.split(codeTokens).map((token, index) => {
    if (!token) return null;
    let className = "";
    if (/^(\/\/|#|\/\*)/.test(token)) className = "syntax-comment";
    else if (/^["'`]/.test(token)) className = "syntax-string";
    else if (/^<\/?[A-Za-z]/.test(token)) className = "syntax-tag";
    else if (/^\d/.test(token)) className = "syntax-number";
    else if (keywords.has(token)) className = "syntax-keyword";
    else if (/^[{}()[\].,:;]$/.test(token)) className = "syntax-punctuation";
    return className ? <span className={className} key={index}>{token}</span> : <Fragment key={index}>{token}</Fragment>;
  });
}

function inline(text: string) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`") && part.endsWith("`")) return <code className="inline-code" key={index}>{part.slice(1, -1)}</code>;
    if (part.startsWith("*") && part.endsWith("*")) return <em key={index}>{part.slice(1, -1)}</em>;
    return <Fragment key={index}>{part}</Fragment>;
  });
}

function textBlocks(text: string) {
  return text.trim().split(/\n{2,}/).filter(Boolean).map((block, index) => {
    const heading = block.match(/^(#{1,4})\s+(.+)$/);
    if (heading) return <h3 key={index}>{inline(heading[2])}</h3>;
    const rows = block.split("\n");
    if (rows.every(row => /^\s*[-*]\s+/.test(row))) {
      return <ul key={index}>{rows.map((row, rowIndex) => <li key={rowIndex}>{inline(row.replace(/^\s*[-*]\s+/, ""))}</li>)}</ul>;
    }
    if (rows.every(row => /^\s*\d+[.)]\s+/.test(row))) {
      return <ol key={index}>{rows.map((row, rowIndex) => <li key={rowIndex}>{inline(row.replace(/^\s*\d+[.)]\s+/, ""))}</li>)}</ol>;
    }
    if (rows.every(row => /^\s*>\s?/.test(row))) {
      return <blockquote key={index}>{rows.map((row, rowIndex) => <Fragment key={rowIndex}>{rowIndex > 0 && <br />}{inline(row.replace(/^\s*>\s?/, ""))}</Fragment>)}</blockquote>;
    }
    return <p key={index}>{rows.map((row, rowIndex) => <Fragment key={rowIndex}>{rowIndex > 0 && <br />}{inline(row)}</Fragment>)}</p>;
  });
}

function CodeBlock({ language, content }: { language: string; content: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch { setCopied(false); }
  }
  return <section className="answer-code-block">
    <header><span>{language || "CODE"}</span><button type="button" onClick={copy}>{copied ? "Copied" : "Copy"}</button></header>
    <pre><code>{colorCode(content)}</code></pre>
  </section>;
}

export default function AnswerContent({ content }: { content: string }) {
  const parts: Part[] = [];
  const fence = /```([\w+#.-]*)[^\S\r\n]*\r?\n([\s\S]*?)```/g;
  let previous = 0;
  for (const match of content.matchAll(fence)) {
    const start = match.index ?? 0;
    if (start > previous) parts.push({ kind: "text", content: content.slice(previous, start) });
    parts.push({ kind: "code", language: match[1] || "", content: match[2].replace(/\n+$/, "") });
    previous = start + match[0].length;
  }
  if (previous < content.length) parts.push({ kind: "text", content: content.slice(previous) });
  if (!parts.length) parts.push({ kind: "text", content });
  return <div className="answer-text answer-markdown">{parts.map((part, index) => part.kind === "code"
    ? <CodeBlock key={index} language={part.language || ""} content={part.content} />
    : <div className="answer-prose" key={index}>{textBlocks(part.content)}</div>)}</div>;
}
