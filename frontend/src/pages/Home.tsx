import {ArrowUpRight} from 'lucide-react'
import {asset, sample} from '../services/api'
import {Badge, Compare, Start} from '../components/shared'
import {classes} from '../types'

const references = [
  {id: 2, note: 'Surface sans défaut visible'},
  {id: 3, note: 'Irrégularité de texture'},
  {id: 1, note: 'Cassure de la pièce'},
]

export function Home() {
  return <>
    <section className="hero card">
      <div className="intro">
        <div className="kicker">Inspection visuelle</div>
        <h1>Contrôle qualité des tuiles magnétiques</h1>
        <p>Repérez les défauts de surface à partir d’une photo et examinez les zones qui ont influencé la prédiction.</p>
        <Start/>
      </div>
      <figure className="scope">
        <Compare src={sample(1)} cam={asset('example_cam.png')}/>
        <figcaption><span>Exemple 01 · Cassure</span>Glissez pour comparer</figcaption>
      </figure>
    </section>
    <div className="heading examples">
      <h2>Échantillons de référence</h2>
      <span>Sélectionnez une pièce pour l’inspecter.</span>
    </div>
    <div className="grid three">
      {classes.map((label,i)=>{
        const {id,note}=references[i]
        return <a key={label} className="card example" href={'#inspection/'+id}>
          <img src={sample(id)} alt=""/>
          <div><Badge value={label}/><p>{note}</p></div>
          <ArrowUpRight size={17} aria-hidden="true"/>
        </a>
      })}
    </div>
  </>
}
