// Older guides store typeset symbols as Unicode; newer guides can supply TeX directly.
// Translate the notation as written, without evaluating, simplifying or changing its operators.
const glyphs: Record<string, string> = {
  '−':'-', '·':'\\cdot', '×':'\\times', '÷':'\\div', '±':'\\pm', '∓':'\\mp',
  '→':'\\to', '←':'\\leftarrow', '↦':'\\mapsto', '↔':'\\leftrightarrow', '⇒':'\\Rightarrow', '⇔':'\\Leftrightarrow',
  '≤':'\\le', '≥':'\\ge', '≠':'\\ne', '≈':'\\approx', '≡':'\\equiv', '≅':'\\cong', '∼':'\\sim',
  '⊆':'\\subseteq', '⊂':'\\subset', '≺':'\\prec', '≽':'\\succeq', '⪰':'\\succeq', '∝':'\\propto',
  '∧':'\\land', '∨':'\\lor', '¬':'\\neg', '⊤':'\\top', '⊥':'\\bot', '∅':'\\emptyset',
  '∈':'\\in', '∉':'\\notin', '∪':'\\cup', '∩':'\\cap', '∀':'\\forall', '∃':'\\exists',
  '∂':'\\partial', '∇':'\\nabla', '∫':'\\int', '∮':'\\oint', '∑':'\\sum', '∏':'\\prod', '∞':'\\infty',
  '⊕':'\\oplus', '⊗':'\\otimes', '∥':'\\Vert', '‖':'\\Vert', 'ℓ':'\\ell', 'ℏ':'\\hbar',
  'ℝ':'\\mathbb{R}', 'ℤ':'\\mathbb{Z}', 'ℛ':'\\mathcal{R}', '½':'\\tfrac12', '¼':'\\tfrac14',
  '⟨':'\\langle', '〈':'\\langle', '⟩':'\\rangle', '〉':'\\rangle', '⌊':'\\lfloor', '⌋':'\\rfloor', '⌈':'\\lceil', '⌉':'\\rceil',
  '⋯':'\\cdots', '…':'\\ldots', '↓':'\\downarrow', '↑':'\\uparrow', '√':'\\surd',
  'α':'\\alpha','β':'\\beta','γ':'\\gamma','δ':'\\delta','ε':'\\varepsilon','η':'\\eta','θ':'\\theta','κ':'\\kappa',
  'λ':'\\lambda','μ':'\\mu','ν':'\\nu','ξ':'\\xi','π':'\\pi','ρ':'\\rho','σ':'\\sigma','τ':'\\tau',
  'φ':'\\phi','χ':'\\chi','ψ':'\\psi','ω':'\\omega','Γ':'\\Gamma','Δ':'\\Delta','Θ':'\\Theta','Λ':'\\Lambda',
  'Ξ':'\\Xi','Π':'\\Pi','Σ':'\\Sigma','Φ':'\\Phi','Ψ':'\\Psi','Ω':'\\Omega',
  '{':'\\{','}':'\\}','%':'\\%','&':'\\&','#':'\\#','$':'\\$','\\':'\\setminus',
};
const accents: Record<string,string> = {'\u0307':'dot','\u0308':'ddot','\u0304':'bar','\u0302':'hat','\u0303':'tilde'};
const sub = '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒᵣₛₜᵤᵥₓᵦᵧ꜀';
const sup = '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿⁱᵀᵏᵗᴺˢᵈᵇᵃᴬᵖᵐᵘᴱᴮʳᶠᵅᴸᴳᴿᴹᴰᐟ†′″°';
const scriptChars: Record<string,string> = {'ᵅ':'\\alpha','†':'\\dagger','′':'\\prime','″':'\\prime\\prime','°':'\\circ','꜀':'c','ᐟ':'/','−':'-'};
const functions = new Set('sin cos tan sinh cosh tanh exp log ln lim max min det gcd sup inf dim arg'.split(' '));
function atom(char: string) { return glyphs[char] ?? char; }
function word(w:string) {return functions.has(w) ? '\\'+w : w.length===1 ? w : '\\mathrm{'+w+'}';}

export function lessonFormulaTex(source: string): string | undefined {
  if (/\\(?:operatorname|mu|nu|sigma|lfloor|min)/.test(source)) return source;
  if (!/[=+−<>^_()[\]{}\d]|[^\x00-\x7F]/.test(source)) return;
  const text=source.replace(/[ūŶŷżṙẊȳṠ]/g, letter=>letter.normalize('NFD')), out:string[]=[];
  for(let i=0;i<text.length;){
    const char=text[i++];
    if(sub.includes(char) || sup.includes(char)){
      const chars=sub.includes(char)?sub:sup;
      let group=char;
      while(i<text.length && chars.includes(text[i])) group+=text[i++];
      const script=Array.from(group,c=>scriptChars[c] ?? atom(c.normalize('NFKC'))).join(' ');
      out.push('{'+(out.pop() ?? '')+'}'+(chars===sub?'_':'^')+'{'+script+'}');
    } else if(accents[char]){
      out.push('\\'+accents[char]+'{'+(out.pop() ?? '')+'}');
    } else if(char==='_' || char==='^'){
      // Keep parentheses and signs visible when the original explicitly groups an exponent.
      const group=/^\(([^()]+)\)|^\{([^{}]+)\}|^([+-]?(?:\d+(?:\.\d+)?|[a-zA-Z]+|[α-ωΑ-Ω]))/.exec(text.slice(i));
      if(group){
        const script=group[1] ?? group[2] ?? group[3];
        out.push('{'+(out.pop() ?? '')+'}'+char+'{'+(lessonFormulaTex(script) ?? word(script))+'}'); i+=group[0].length;
      } else out.push(char==='_'?'\\_':'\\text{\\textasciicircum}');
    } else if(/[a-zA-Z]/.test(char)){
      let w=char;
      while(i<text.length && /[a-zA-Z]/.test(text[i])) w+=text[i++];
      out.push(word(w));
    } else if(/\s/.test(char)) out.push('\\,');
    else out.push(atom(char));
  }
  return out.join(' ');
}

// Restrict prose substitutions to standalone, unambiguous mathematical spans.
// Links, code, existing KaTeX and executable examples are handled outside this function.
const inline = /(?<![\w./-])P\(([A-Za-z])\|([A-Za-z])\)|(?<![\w./:-])([+-]?\d{1,9})\/(\d{1,9})(?![\w./:-])|(?<![\w.])\((-?\d+(?:\.\d+)?(?:,\s*-?\d+(?:\.\d+)?){1,3})\)(?!\w)/g;
export function proseNotation(text: string): {value:string;math:boolean}[] {
  const parts: {value:string;math:boolean}[]=[];
  let start=0;
  for(const m of text.matchAll(inline)){
    const at=m.index!;
    if(m[4] && Number(m[4])===0) continue;
    if(at>start)parts.push({value:text.slice(start,at),math:false});
    parts.push({value:m[1] ? 'P('+m[1]+'\\mid '+m[2]+')' : m[5] ? '('+m[5]+')' : '\\tfrac{'+m[3]+'}{'+m[4]+'}',math:true});
    start=at+m[0].length;
  }
  if(start<text.length)parts.push({value:text.slice(start),math:false});
  return parts;
}
