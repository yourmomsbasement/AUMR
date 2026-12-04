#![allow(dead_code, non_snake_case, clippy::upper_case_acronyms)]
// Includes the repository's async implementation. Only its COM
// registration types are stubbed, so no Windows SDK or Cargo dependencies are needed.
#[path = "../crates/victory-hle/src/modules"]
mod modules {
    pub mod xgameruntime {
        pub type HRESULT = i32;
        pub const S_OK: i32 = 0;
        #[derive(Clone, Copy)]
        pub struct Guid {
            pub data1: u32,
            pub data2: u16,
            pub data3: u16,
            pub data4: [u8; 8],
        }
        pub struct Methods<const N: usize>(pub [*const (); N]);
        unsafe impl<const N: usize> Sync for Methods<N> {}
        pub struct Object {
            vtable: *const *const (),
        }
        unsafe impl Sync for Object {}
        impl Object {
            pub const fn new<const N: usize>(
                _: &'static str,
                methods: &'static Methods<N>,
            ) -> Self {
                Self {
                    vtable: methods.0.as_ptr(),
                }
            }
        }
        pub type Interface = (Guid, Guid, &'static Object);
        pub extern "system" fn add_ref(_: *const Object) -> u32 {
            1
        }
        pub extern "system" fn missing<const N: usize>(_: *const Object) -> HRESULT {
            -1
        }
        pub fn method<F: Copy>(object: &Object, slot: usize) -> F {
            unsafe { std::mem::transmute_copy(&*object.vtable.add(slot / 8)) }
        }
    }
    #[path = "xasync.rs"]
    pub mod xasync;
}
