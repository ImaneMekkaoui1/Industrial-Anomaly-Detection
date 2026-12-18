import {ArrowUpRight, MoveHorizontal} from 'lucide-react'
import {asset, sample} from '../services/api'
import {Badge,Compare,Start} from '../components/shared'
import {classes} from '../types'

const notes=['Surface sans défaut visible','Texture irrégulière ou soufflure','Fissure ou cassure de la pièce']
export function Home(){
  return <>
    <section className="hero">
      <div>
        <div className="kicker"><b/> Vision industrielle</div>
        <h1>Contrôle qualité des<br/><em>tuiles magnétiques</em></h1>
        <p>Repérez les défauts de surface et les cassures sur vos images. Comparez la pièce aux zones qui ont influencé la décision de l’IA.</p>
        <Start/>
      </div>
      <div className="scope">
        <Compare src={sample(1)} cam={asset('example_cam.png')}/>
        <small><MoveHorizontal size={16}/> Déplacez le curseur pour comparer</small>
      </div>
    </section>
    <div className="heading examples"><div><div className="kicker">Jeu de test</div><h2>Trois états de surface</h2></div>
      <span>Choisissez un exemple pour l’inspecter.</span></div>
    <div className="grid three">
      {classes.map((label,i)=><a key={label} className="card example" href={'#inspection/'+[2,3,1][i]}>
        <img src={sample([2,3,1][i])} alt="Échantillon de tuile magnétique"/>
        <div><Badge value={label}/><p>{notes[i]}</p></div><ArrowUpRight size={18}/>
      </a>)}
    </div>
  </>
}
