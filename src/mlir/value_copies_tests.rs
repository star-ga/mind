use super::insert_value_copies as copies;

/// One function on the text the first stage prints.
fn func(args: &str, body: &str) -> String {
    format!("module {{\n  func.func @f({args}) -> i64 {{\n{body}  }}\n}}\n")
}

const READ: &str = "%arg0: tensor<2xi64> {bufferization.access = \"read\"}";
const PARAM: &str = "%arg0: tensor<2xi64>, %arg1: i1";

/// A store in a branch, `VALUE` read after it.
fn branch(args: &str, value: &str, head: &str) -> String {
    let body = "HEAD    cf.cond_br %arg1, ^bb1, ^bb2(VALUE : tensor<2xi64>)\n  ^bb1:  // pred: ^bb0\n    %inserted = tensor.insert %c5 into VALUE[%c0] : tensor<2xi64>\n    cf.br ^bb2(%inserted : tensor<2xi64>)\n  ^bb2(%1: tensor<2xi64>):  // 2 preds: ^bb0, ^bb1\n    %2 = tensor.extract VALUE[%c0] : tensor<2xi64>\n    %3 = tensor.extract %1[%c0] : tensor<2xi64>\n    return %3 : i64\n";
    func(args, &body.replace("HEAD", head).replace("VALUE", value))
}

#[test]
fn a_store_into_a_parameter_goes_to_one_copy_in_the_branch() {
    let text = branch(PARAM, "%arg0", "");
    let got = copies(&text);
    let want = text.replace("%arg0: tensor<2xi64>", READ).replace(
        "    %inserted = tensor.insert %c5 into %arg0[%c0]",
        "    %vcopy0_to = bufferization.alloc_tensor() : tensor<2xi64>\n    %vcopy0 = linalg.copy ins(%arg0 : tensor<2xi64>) outs(%vcopy0_to : tensor<2xi64>) -> tensor<2xi64>\n    %inserted = tensor.insert %c5 into %vcopy0[%c0]",
    );
    assert_ne!(want, text);
    assert_eq!(got, want);
}

#[test]
fn a_loop_copies_its_parameter_one_time_before_it() {
    let body = "    cf.br ^bb1(%c0, %arg0 : index, tensor<2xi64>)\n  ^bb1(%0: index, %1: tensor<2xi64>):  // 2 preds: ^bb0, ^bb2\n    cf.cond_br %arg1, ^bb2, ^bb3\n  ^bb2:  // pred: ^bb1\n    %4 = tensor.extract %1[%0] : tensor<2xi64>\n    %inserted = tensor.insert %4 into %1[%0] : tensor<2xi64>\n    cf.br ^bb1(%0, %inserted : index, tensor<2xi64>)\n  ^bb3:  // pred: ^bb1\n    %5 = tensor.extract %1[%c0] : tensor<2xi64>\n    return %5 : i64\n";
    let got = copies(&func(PARAM, body));
    assert_eq!(got.matches("linalg.copy").count(), 1, "{got}");
    assert!(got.contains("cf.br ^bb1(%c0, %vcopy0 : index,"), "{got}");
    assert!(got.contains("into %1[%0]"), "{got}");
}

#[test]
fn a_block_argument_read_after_a_store_is_copied() {
    // `%9` is the array after an earlier `if`, `%8` one built in place.
    let head = "    cf.br ^bb9(%8 : tensor<2xi64>)\n  ^bb9(%9: tensor<2xi64>):  // pred: ^bb0\n";
    let got = copies(&branch("%arg1: i1", "%9", head));
    let copy = "    %vcopy0 = bufferization.alloc_tensor() copy(%9) : tensor<2xi64>\n    %inserted = tensor.insert %c5 into %vcopy0[%c0]";
    assert!(got.contains(copy), "{got}");
    assert_eq!(got.matches("vcopy").count(), 2, "{got}");
    // The reader may stand any number of blocks later.
    let far = "    cf.br ^bb3\n  ^bb3:  // pred: ^bb2\n    cf.br ^bb4\n  ^bb4:  // pred: ^bb3\n    %2 = tensor.extract %9";
    let text = branch("%arg1: i1", "%9", head).replace("    %2 = tensor.extract %9", far);
    assert!(copies(&text).contains(copy));
}

#[test]
fn a_value_on_an_edge_two_times_gets_two_buffers() {
    let body = "    cf.br ^bb1(%8, %8 : tensor<2xi64>, tensor<2xi64>)\n  ^bb1(%1: tensor<2xi64>, %2: tensor<2xi64>):  // pred: ^bb0\n    %inserted = tensor.insert %c5 into %1[%c0] : tensor<2xi64>\n    %3 = tensor.extract %2[%c0] : tensor<2xi64>\n    %4 = tensor.extract %inserted[%c0] : tensor<2xi64>\n    return %4 : i64\n";
    let got = copies(&func("", body));
    assert!(got.contains("cf.br ^bb1(%vcopy0, %8 :"), "{got}");
    // Read only: the two names may share.
    let read = body.replace(
        "%inserted = tensor.insert %c5 into %1[%c0]",
        "%7 = tensor.insert %c5 into %6[%c0]",
    );
    let text = func("", &read);
    assert_eq!(copies(&text), text);
}

#[test]
fn the_result_of_a_call_may_be_its_argument() {
    let body = "    %0 = call @id(%8, %c1) : (tensor<2xi64>, i64) -> tensor<2xi64>\n    %inserted = tensor.insert %c5 into %0[%c0] : tensor<2xi64>\n    %3 = tensor.extract %8[%c0] : tensor<2xi64>\n    return %3 : i64\n";
    let got = copies(&func("", body));
    assert!(got.contains("call @id(%vcopy0, %c1)"), "{got}");
    let text = func("", &body.replace("extract %8", "extract %inserted"));
    assert_eq!(copies(&text), text);
}

#[test]
fn locations_and_constants_do_not_hide_or_make_a_copy() {
    let text =
        branch(PARAM, "%arg0", "").replace(" : tensor<2xi64>\n", " : tensor<2xi64> loc(#loc3)\n");
    let copy = "linalg.copy ins(%arg0 : tensor<2xi64>) outs(%vcopy0_to : tensor<2xi64>) ->";
    assert_eq!(copies(&text).matches(copy).count(), 1);
    let text = text.replace("%arg0: tensor<2xi64>", "%arg0: tensor<2xi64> loc(#loc1)");
    assert!(copies(&text).contains(&format!("{READ} loc(#loc1), %arg1")));
    // The pass copies a constant by itself, but not the result of a call that is one.
    let head = "    %cst = arith.constant dense<[1, 2]> : tensor<2xi64>\n";
    let text = branch("%arg1: i1", "%cst", head);
    assert_eq!(copies(&text), text);
    let body = head.to_string()
        + "    %0 = call @id(%cst) : (tensor<2xi64>) -> tensor<2xi64>\n    %inserted = tensor.insert %c5 into %0[%c0] : tensor<2xi64>\n    return %c5 : i64\n";
    let got = copies(&func("", &body));
    assert!(got.contains("call @id(%vcopy0)"), "{got}");
}

#[test]
fn a_function_does_not_return_the_buffer_of_a_constant() {
    // A caller stores into a result: `%7`. `%9` is made by a store of its own.
    let store = "    %7 = call @g() : () -> tensor<2xi64>\n    %8 = tensor.insert %c5 into %7[%c0] : tensor<2xi64>\n    %9 = tensor.insert %c5 into %6[%c0] : tensor<2xi64>\n";
    let head = "    %cst = arith.constant dense<[1, 2]> : tensor<2xi64>\n".to_string() + store;
    let body = head.clone() + "    return %cst : tensor<2xi64>\n";
    let got = copies(&func("", &body));
    let copy = "%vcopy0 = bufferization.alloc_tensor() copy(%cst) : tensor<2xi64>\n    return %vcopy0 : tensor<2xi64>\n";
    assert!(got.contains(copy), "{got}");
    // Without a store into the result of a call a constant is returned as it is.
    let none = body.replace("into %7[", "into %5[");
    assert!(!copies(&func("", &none)).contains("vcopy"));
    // The constant through an edge of a branch.
    let edge = head
        + "    cf.br ^bb1(%cst : tensor<2xi64>)\n  ^bb1(%1: tensor<2xi64>):  // pred: ^bb0\n    return %1 : tensor<2xi64>\n";
    assert!(copies(&func("", &edge)).contains("alloc_tensor() copy(%1) :"));
    // What a store made is a buffer of its own, and so is a parameter's caller's.
    let made = body.replace("return %cst", "return %9");
    assert!(!copies(&func("", &made)).contains("vcopy"));
    let written = made.replace("into %6[", "into %cst[");
    assert!(!copies(&func("", &written)).contains("vcopy"));
    let text = func(
        PARAM,
        &(store.to_string() + "    return %arg0 : tensor<2xi64>\n"),
    );
    assert!(!copies(&text).contains("vcopy"));
}

#[test]
fn a_selected_array_is_one_of_two() {
    let body = "    %0 = arith.select %arg1, %8, %9 : tensor<2xi64>\n    %inserted = tensor.insert %c5 into %0[%c0] : tensor<2xi64>\n    %3 = tensor.extract %9[%c0] : tensor<2xi64>\n    return %3 : i64\n";
    let got = copies(&func("%arg1: i1", body));
    assert!(got.contains("select %arg1, %8, %vcopy0 :"), "{got}");
    assert_eq!(got.matches("vcopy").count(), 2, "{got}");
}

#[test]
fn a_text_without_a_store_is_returned_as_it_is() {
    let text = branch(PARAM, "%arg0", "").replace("tensor.insert %c5 into", "tensor.other");
    assert_eq!(copies(&text), text);
}
