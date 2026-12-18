function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function renderResult(r,into){
  if(r.error){into.innerHTML='<p class="bad">'+esc(r.error)+'</p>';return}
  let top='';const t=r.tagore;
  if(t){const pc=Math.round(t.probability*100);
    if(!t.is_tagore)top='<div class="warn" style="border-left-color:var(--accent)"><b>This probably is not a Rabindra Sangeet song.</b> Tagore probability: '+pc+'%. The category model only knows Tagore\'s four categories, so its guess is hidden below.</div>';
    else if(t.uncertain)top='<div class="warn">Not sure this is Rabindra Sangeet (Tagore probability '+pc+'%). Treat the category as uncertain.</div>';
    else top='<p class="muted" style="margin:0 0 6px">✓ Looks like Rabindra Sangeet (Tagore probability '+pc+'%)</p>';}
  let h='<p class="muted" style="margin:0">Predicted parjaay</p><p class="big bn">'+esc(r.label)+' <span class="muted" style="font-size:1rem">'+esc(r.english)+'</span></p>';
  (r.warnings||[]).forEach(w=>h+='<div class="warn">'+esc(w)+'</div>');
  h+='<h3 style="margin-bottom:4px">Relative scores</h3>';
  r.scores.forEach(s=>{const p=Math.round(s.score*100);h+='<div class="bar"><span class="n bn">'+esc(s.label)+'</span><span class="t"><i style="width:'+p+'%"></i></span><span class="p">'+p+'%</span></div>'});
  h+='<p class="muted">These are relative scores between the four categories, not calibrated probabilities. With ~56–61% accuracy, treat them as a hint.</p>';
  if(r.ngrams&&r.ngrams.length){h+='<h3 style="margin-bottom:4px">What pushed this prediction</h3><div>'+r.ngrams.map(n=>'<span class="chip bn" title="weight '+n.weight+'">'+esc(n.ngram)+'</span>').join('')+'</div><p class="muted">Character fragments of your text that the model associates most with this category.</p>'}
  if(t&&!t.is_tagore)h='<details><summary>Show the category guess anyway (unreliable)</summary>'+h+'</details>';
  into.innerHTML=top+h;
}
function renderSimilar(list,into){
  if(!list||!list.length){into.innerHTML='<p class="muted">No similar songs found.</p>';return}
  into.innerHTML=list.map(s=>'<a class="item" href="/library?id='+encodeURIComponent(s.id)+'"><span class="tt bn">'+esc(s.title)+(s.exact?' <span class="tag">same song</span>':'')+'</span><span class="tag bn">'+esc(s.label)+'</span><span class="muted">'+Math.round(s.similarity*100)+'%</span></a>').join('')
}
function songPicker(input,drop,onPick){
  let t;
  input.addEventListener('input',()=>{clearTimeout(t);t=setTimeout(async()=>{
    const q=input.value.trim();if(!q){drop.innerHTML='';return}
    const r=await (await fetch('/api/songs?q='+encodeURIComponent(q))).json();
    drop.innerHTML=r.songs.slice(0,6).map(s=>'<div class="bn" data-id="'+esc(s.id)+'">'+esc(s.title)+' <span class="muted">'+esc(s.id)+'</span></div>').join('')||'<div class="muted">No match</div>'},250)});
  drop.addEventListener('click',async e=>{const d=e.target.closest('[data-id]');if(!d)return;
    const r=await (await fetch('/api/song/'+encodeURIComponent(d.dataset.id))).json();
    drop.innerHTML='';input.value=r.title;onPick(r)});
}
