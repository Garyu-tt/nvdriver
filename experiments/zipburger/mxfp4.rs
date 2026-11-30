//! Userspace reference for GGUF MXFP4 blocks: scale byte then 16 packed bytes.
//! GGML layout pairs element i with i+16, unlike R03 interleaved nibbles.
pub const BLOCK_BYTES: usize = 17;
const M: [i8;16]=[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12];
pub fn gguf_block_dot(block: &[u8], x: &[f64]) -> Option<f64> {
    if block.len()!=17 || x.len()!=32 || block[0]==255 || x.iter().any(|v| !v.is_finite()) {return None;}
    let mut sum=0.0;
    for i in 0..16 {
        let b=block[i+1];
        sum+=M[(b&15) as usize] as f64*x[i]+M[(b>>4) as usize] as f64*x[i+16];
    }
    // Construct exact binary scale 2^(E8M0-128) without libm.
    let scale=f64::from_bits(((block[0] as u64+895)<<52) as u64);
    Some(sum*scale)
}
pub fn gguf_to_r03(block:&[u8], packed:&mut [u8;16])->Option<u8>{
    if block.len()!=17 || block[0]==255 {return None;}
    for i in 0..8 {
        let a=block[1+2*i];let b=block[2+2*i];
        packed[i]=(a&15)|((b&15)<<4);
        packed[i+8]=(a>>4)|(b&240);
    }
    Some(block[0])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn layout(){
        let mut b=[0u8;17];b[0]=127;b[1]=0x21;
        let mut x=[0.0;32];x[0]=2.0;x[16]=3.0;
        assert_eq!(gguf_block_dot(&b,&x),Some(4.0));
        let mut p=[0;16];assert_eq!(gguf_to_r03(&b,&mut p),Some(127));
        assert_eq!(p[0],1);assert_eq!(p[8],2);
    }
}
