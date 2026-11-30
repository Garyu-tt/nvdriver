//! Exact shared mantissa dictionary. Scale remains per logical block.
use crate::mxfp4::gguf_block_dot;
pub struct BlockRef { pub basis: u32, pub scale: u8 }
pub fn encode(weights: &[u8], bases: &mut [[u8;16]], refs: &mut [BlockRef]) -> Option<usize> {
    if weights.len()%17!=0 || refs.len()!=weights.len()/17 || weights.chunks_exact(17).any(|b|b[0]==255) {return None;}
    let mut used=0usize;
    for (b,r) in weights.chunks_exact(17).zip(refs.iter_mut()) {
        let k=match bases[..used].iter().position(|v|v.as_slice()==&b[1..]) {
            Some(k)=>k,
            None=>{if used>=bases.len() || used>u32::MAX as usize{return None;} bases[used].copy_from_slice(&b[1..]);used+=1;used-1}
        };
        *r=BlockRef{basis:k as u32,scale:b[0]};
    }
    Some(used)
}
pub fn dot(bases:&[[u8;16]], r:&BlockRef, x:&[f64])->Option<f64>{
    let mut b=[0u8;17];b[0]=r.scale;b[1..].copy_from_slice(bases.get(r.basis as usize)?);
    gguf_block_dot(&b,x)
}
pub fn packed_size(bases:usize,blocks:usize)->Option<usize>{
    bases.checked_mul(16)?.checked_add(blocks.checked_mul(5)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn shared_mantissas(){
        let mut w=[0u8;34];w[0]=127;w[17]=128;w[1]=0x21;w[18]=0x21;
        let mut bases=[[0;16];2];let mut refs=[BlockRef{basis:0,scale:0},BlockRef{basis:0,scale:0}];
        assert_eq!(encode(&w,&mut bases,&mut refs),Some(1));
        let x=[1.0;32];
        for (b,r) in w.chunks_exact(17).zip(refs.iter()){
            assert_eq!(dot(&bases[..1],r,&x),gguf_block_dot(b,&x));
        }
        assert_eq!(packed_size(1,2),Some(26));
    }
}
