import {useState,useEffect,useRef} from 'react'
import {CloudUpload,ScanLine,LoaderCircle,Timer,CheckCircle2,ArrowRight} from 'lucide-react'
import {BarChart,Bar,Cell,ResponsiveContainer,XAxis,YAxis,LabelList} from 'recharts'
import {Heading,Badge,Compare,Export,Start,useData} from '../components/shared'
import {api,request,percent,sample,stamp,validate} from '../services/api'
import {classes,labels,colors,type Detail,type Row} from '../types'

export function Inspect({sampleId}:{sampleId?:string}){
  const [file,setFile]=useState<File>()
  const [preview,show]=useState('')
  const [error,fail]=useState('')
  const [busy,work]=useState(false)
  const [drag,hover]=useState(false)
  const [broken,hide]=useState(false)
  const input=useRef<HTMLInputElement>(null)
  function choose(f?:File){
    if(!f)return
    const warning=validate(f)
    fail(warning)
    hide(false)
    setFile(warning?undefined:f)
  }
  useEffect(()=>{
    if(!file){show('');return}
    const url=URL.createObjectURL(file)
    show(url)
    return ()=>URL.revokeObjectURL(url)
  },[file])
  useEffect(()=>{
    if(!sampleId||!/^([123])$/.test(sampleId))return
    let active=true
    work(true)
    const filename='exemple_'+sampleId+'.jpg'
    request('/assets/'+filename).then(r=>r.blob()).then(blob=>{
      if(active)choose(new File([blob],filename,{type:'image/jpeg'}))
    }).catch(e=>fail(e.message)).finally(()=>work(false))
    return ()=>{active=false}
  },[sampleId])
  async function inspect(){
    if(!file || busy)return
    work(true)
    fail('')
    try{
      const body=new FormData()
      body.append('file',file)
      const data=await api<{id:number}>('/predict',{method:'POST',body})
      sessionStorage.setItem('last',String(data.id))
      if(location.hash.startsWith('#inspection'))location.hash='resultats/'+data.id
    }catch(e){fail((e as Error).message)}
    finally{work(false)}
  }
  return <>
    <Heading tag="Nouvelle analyse" title="Inspection intelligente"/>
    <div className="grid columns">
      <section className="card">
        <h2>Image de la pièce</h2>
        <input hidden type="file" ref={input} accept=".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff" onChange={e=>{choose(e.target.files?.[0]);e.target.value=''}}/>
        <button disabled={busy} className={'drop '+(drag?'hover':'')} onDragOver={e=>{e.preventDefault();hover(true)}} onDragLeave={()=>hover(false)}
          onDrop={e=>{e.preventDefault();hover(false);if(!busy)choose(e.dataTransfer.files[0])}} onClick={()=>input.current?.click()}>
          <CloudUpload size={34}/><strong>Déposez une image ou cliquez pour parcourir</strong>
          <small>JPG, PNG, BMP, TIFF ou WebP · 10 Mo maximum</small>
        </button>
        <h3>Ou utilisez un échantillon</h3>
        <div className="samples">{[1,2,3].map(n=><a href={'#inspection/'+n} key={n}><img src={sample(n)} alt=""/>Exemple {n}</a>)}</div>
      </section>
      <section className="card">
        <h2>Aperçu</h2>
        {file?<><div className="preview">{preview&&!broken?<img onError={()=>hide(true)} src={preview} alt="Image sélectionnée"/>:
          'Aperçu indisponible. Le service vérifiera le contenu du fichier.'}</div>
          <p className="caption">{file.name} · {(file.size/1024).toFixed(1)} Ko</p></>:
          <div className="preview">Sélectionnez une photo de tuile magnétique.</div>}
        {error&&<p role="alert">{error}</p>}
        <button disabled={!file||busy} onClick={inspect} className="primary wide">
          {busy?<><LoaderCircle className="spin"/>Traitement en cours…</>:<><ScanLine size={19}/>{error&&file?'Réessayer':'Lancer l’inspection'}</>}
        </button>
        <small>L’analyse et les images seront enregistrées dans l’historique local.</small>
      </section>
    </div>
  </>
}

function Review({data}:{data:Detail}){
  const [status,set]=useState(data.feedback_status||'correct')
  const [truth,correct]=useState(data.feedback_true_class||'')
  const [comment,write]=useState(data.feedback_comment||'')
  const [state,update]=useState(data.feedback_status?'Avis enregistré':'')
  const [busy,sending]=useState(false)
  return <form className="card review" onChange={()=>update('')} onSubmit={async e=>{
    e.preventDefault()
    sending(true)
    try{
      await api<Row>('/history/'+data.id+'/feedback',{method:'PUT',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({status,comment,true_class:status==='incorrect'?truth:null})})
      update('Avis enregistré')
    }catch(error){update((error as Error).message)}
    finally{sending(false)}
  }}>
    <h3>Votre contrôle</h3>
    <select aria-label="Avis" value={status} onChange={e=>set(e.target.value as typeof status)}>
      <option value="correct">Prédiction correcte</option><option value="incorrect">Prédiction incorrecte</option>
    </select>
    {status==='incorrect'&&<select required aria-label="Classe réelle" value={truth} onChange={e=>correct(e.target.value)}>
      <option value="">Classe observée</option>{classes.filter(k=>k!==data.predicted_class).map(k=><option value={k} key={k}>{labels[k]}</option>)}
    </select>}
    <input aria-label="Commentaire" maxLength={500} placeholder="Commentaire facultatif" value={comment} onChange={e=>write(e.target.value)}/>
    <button disabled={busy}><CheckCircle2 size={16}/>Enregistrer</button>
    {state&&<small role="status">{state}</small>}
  </form>
}

export function Results({id}:{id:string|null}){
  if(!id)return <div className="empty">Aucune inspection sélectionnée.<Start/><a href="#historique">Parcourir l’historique</a></div>
  return <Report id={Number(id)}/>
}

function Report({id}:{id:number}){
  const {data:r,pending}=useData<Detail>('/history/'+id)
  if(!r)return pending
  const png='data:image/png;base64,'
  return <>
    <Heading tag={'Inspection Nº '+r.id+'  ·  '+stamp(r.created_at)} title="Résultats d’inspection">
      <div className="actions"><Export query={'id='+id}/><a className="btn primary" href="#inspection">Nouvelle inspection <ArrowRight size={16}/></a></div>
    </Heading>
    <div className="grid columns">
      <section className="card">
        <h2>{r.filename}</h2>
        {r.original_base64?<Compare src={png+r.original_base64} cam={r.gradcam_base64&&png+r.gradcam_base64}/>:<div className="preview">Image non conservée pour cette ancienne inspection.</div>}
        {r.gradcam_base64&&<small>Déplacez le curseur. Les couleurs chaudes indiquent les zones qui influencent la classe prédite. La carte ne délimite pas le défaut.</small>}
      </section>
      <section className="card verdict">
        <div className="paired"><Badge value={r.predicted_class}/><small><Timer size={16}/> {r.total_processing_time_ms.toFixed(1)} ms au total</small></div>
        <div className="score">{percent(r.confidence)} <small>de confiance</small></div>
        <p>{r.message||'Analyse archivée. Interprétation à confirmer par un opérateur.'}</p>
        {r.confidence<.85&&<p className="warning">Prédiction incertaine · vérification humaine recommandée.</p>}
        <h3>Probabilités par classe</h3>
        <div className="bars"><ResponsiveContainer width="100%" height={128}><BarChart data={r.top_3} layout="vertical" margin={{left:0,right:68}}>
          <XAxis type="number" domain={[0,100]} hide/>
          <YAxis type="category" dataKey="display_name" axisLine={false} tickLine={false} width={128} tick={{fontSize:12,fill:'#344662'}}/>
          <Bar isAnimationActive={false} dataKey="probability_percent" barSize={13} radius={5} background={{fill:'#eef2f8',radius:5}}>
            {r.top_3.map(item=><Cell key={item.class_name} fill={colors[item.class_name]}/>)}
            <LabelList dataKey="probability_percent" position="right" formatter={(v:number)=>String(v).replace('.',',')+' %'} fill="#1a3252" fontSize={12}/>
          </Bar>
        </BarChart></ResponsiveContainer></div>
        <small>Inférence en {r.inference_time_ms.toFixed(1)} ms · Score softmax non calibré</small>
      </section>
    </div>
    <Review data={r}/>
  </>
}
