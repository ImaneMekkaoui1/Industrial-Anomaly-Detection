export const labels = {
  etat_normal: 'État normal',
  defaut_superficiel: 'Défaut superficiel',
  defaut_critique: 'Défaut critique',
}
export type Label = keyof typeof labels
export const classes = Object.keys(labels) as Label[]
export const colors = {etat_normal:'var(--normal)',defaut_superficiel:'var(--superficial)',defaut_critique:'var(--critical)'}
export interface Row {
  id:number
  created_at:string
  filename:string
  predicted_class:Label
  predicted_label:string
  confidence:number
  inference_time_ms:number
  total_processing_time_ms:number
  feedback_status:'correct'|'incorrect'|null
  feedback_true_class:Label|null
  feedback_comment:string|null
}
export interface Detail extends Row {
  top_3:{class_name:Label,display_name:string,probability_percent:number}[]
  original_base64:string|null
  gradcam_base64:string|null
  message:string|null
  architecture:string|null
}
export interface Statistics {
  total:number
  counts:Record<Label,number>
  average_ms:number|null
  timeline:{day:string,count:number}[]
}
interface Metrics {
  accuracy:number
  macro_f1:number
  critical_recall:number
  confusion_matrix:number[][]
}
export interface Model {
  framework:string
  architecture:string
  ai_notice:string
  limitations:string[]
  mapping_note:string
  dataset_summary:{total_images_used:number,split_sizes:{train:number,val:number,test:number},target_class_counts:Record<Label,number>}
  classes:{name:Label,display_name:string,source_folders:string[]}[]
  models:Record<string,{architecture_label:string,test_metrics:Metrics,inference_time_ms_cpu:number}>
}
