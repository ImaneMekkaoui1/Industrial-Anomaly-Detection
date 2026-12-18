import {useEffect,useState} from 'react'
import {ArrowRight, ChevronsLeftRight, Download, LoaderCircle} from 'lucide-react'
import {api,request} from '../services/api'
import {labels,type Label} from '../types'

export function useData<T>(path:string) {
  const [data,set]=useState<T>()
  const [error,fail]=useState('')
  const [attempt,retry]=useState(0)
  useEffect(()=>{
    let active=true
    set(undefined)
    fail('')
    api<T>(path).then(value=>{if(active)set(value)}).catch(e=>{if(active)fail(e.message)})
    return ()=>{active=false}
  },[path,attempt])
  const pending = error ? <div className="empty" role="alert">{error}
    <button onClick={()=>retry(attempt+1)}>Réessayer</button></div> :
    <div className="empty" role="status"><LoaderCircle className="spin"/>Chargement…</div>
  return {data,pending}
}
export function Heading({tag,title,children}:{tag:string,title:string,children?:React.ReactNode}){
  return <div className="heading"><div><div className="kicker">{tag}</div><h1>{title}</h1></div>{children}</div>
}
export function Start({title='Commencer une inspection'}:{title?:string}){
  return <a className="btn primary" href="#inspection">{title}<ArrowRight size={17}/></a>
}
export function Badge({value}:{value:Label}){
  return <span className={'badge '+value}>{labels[value]}</span>
}
export function Export({query}:{query:string}){
  const [err,set]=useState('')
  async function download(){
    try{
      set('')
      const url=URL.createObjectURL(await (await request('/export.csv?'+query)).blob())
      const a=document.createElement('a')
      a.href=url
      a.download='tilevision.csv'
      a.click()
      setTimeout(()=>URL.revokeObjectURL(url),1000)
    }catch(e){set((e as Error).message)}
  }
  return <div><button onClick={download}><Download size={16}/>Exporter en CSV</button>{err&&<p role="alert">{err}</p>}</div>
}
export function Compare({src,cam}:{src:string,cam?:string|null}){
  const [pos,set]=useState(48)
  return <div className="compare">
    <img src={src} alt="Tuile originale"/>
    {cam&&<>
      <img src={cam} alt="Superposition Grad-CAM" style={{clipPath:'inset(0 0 0 '+pos+'%)'}}/>
      <span className="label-left">Original</span><span className="label-right">Grad-CAM</span>
      <div className="rule" style={{left:pos+'%'}}><ChevronsLeftRight size={17}/></div>
      <input aria-label="Comparer l’original et Grad-CAM" type="range" min={0} max={100} value={pos} onChange={e=>set(+e.target.value)}/>
    </>}
  </div>
}
